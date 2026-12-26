"""HTTP API with admission control, output checks, metrics and automatic rollback."""
import io
import random
import threading
import time
from collections import deque

from fastapi import FastAPI, HTTPException, Response
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from .backend import Backend
from .quality import check_image
from .registry import Registry


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=300)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class RollbackGuard:
    """Asks for a rollback when too many recent attempts of one version were bad."""

    def __init__(self, window: int = 20, min_samples: int = 10, max_bad_rate: float = 0.3):
        self.recent: deque[bool] = deque(maxlen=window)
        self.min_samples, self.max_bad_rate = min_samples, max_bad_rate
        self.version: str | None = None

    def record(self, version: str, bad: bool) -> bool:
        if version != self.version:
            self.version = version
            self.recent.clear()
        self.recent.append(bad)
        return len(self.recent) >= self.min_samples and sum(self.recent) / len(self.recent) > self.max_bad_rate


def create_app(backend: Backend, registry: Registry, scorer=None, max_queue: int = 4,
               guard: RollbackGuard | None = None) -> FastAPI:
    app = FastAPI(title="Diffusion Reliability Lab")
    guard = guard or RollbackGuard()
    gpu = threading.Lock()  # one generation at a time on a single device
    slots = threading.BoundedSemaphore(max_queue + 1)  # one running + max_queue waiting

    metrics = CollectorRegistry()
    requests = Counter("drl_requests_total", "Requests by final outcome", ["version", "outcome"], registry=metrics)
    failed = Counter("drl_failed_attempts_total", "Bad attempts by reason", ["version", "reason"], registry=metrics)
    latency = Histogram("drl_generation_seconds", "Time in the model", ["version"], registry=metrics,
                        buckets=(0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 30))
    clip = Histogram("drl_clip_score", "Prompt-image agreement", ["version"], registry=metrics,
                     buckets=(10, 15, 20, 22, 24, 26, 28, 30, 32, 34, 36, 40))
    in_flight = Gauge("drl_requests_in_flight", "Running or waiting requests", registry=metrics)
    rollbacks = Counter("drl_rollbacks_total", "Automatic rollbacks", ["from_version"], registry=metrics)

    def attempt(prompt: str, seed: int):
        """One generation. Returns (cfg, image or None, reason or None)."""
        cfg = registry.active()
        start = time.perf_counter()
        try:
            img = backend.generate(prompt, seed, cfg)
            latency.labels(cfg.version).observe(time.perf_counter() - start)
            reasons = check_image(img)
            reason = reasons[0] if reasons else None
        except Exception:
            img, reason = None, "exception"
        if reason:
            failed.labels(cfg.version, reason).inc()
        if guard.record(cfg.version, bad=reason is not None) and registry.rollback(cfg.version):
            rollbacks.labels(cfg.version).inc()
        return cfg, img, reason

    @app.post("/v1/generate")
    def generate(req: GenerateRequest):
        if not slots.acquire(blocking=False):
            requests.labels(registry.active().version, "rejected").inc()
            raise HTTPException(429, "queue full", headers={"Retry-After": "2"})
        in_flight.inc()
        try:
            with gpu:
                seed = req.seed if req.seed is not None else random.randrange(2**31)
                cfg, img, reason = attempt(req.prompt, seed)
                if reason:  # one retry with another seed; it already uses the rolled-back version, if any
                    seed = (seed + 1) % 2**31
                    cfg, img, reason = attempt(req.prompt, seed)
                if reason:
                    requests.labels(cfg.version, "failed").inc()
                    raise HTTPException(502, f"generation failed: {reason}")
                if scorer is not None:
                    clip.labels(cfg.version).observe(scorer.score(req.prompt, img))
            requests.labels(cfg.version, "ok").inc()
            buf = io.BytesIO()
            Image.fromarray((img * 255).round().astype("uint8")).save(buf, format="PNG")
            return Response(buf.getvalue(), media_type="image/png",
                            headers={"X-Model-Version": cfg.version, "X-Seed": str(seed)})
        finally:
            in_flight.dec()
            slots.release()

    @app.get("/health")
    def health():
        return {"status": "ok", "version": registry.active().version}

    @app.get("/metrics")
    def prometheus():
        return Response(generate_latest(metrics), media_type=CONTENT_TYPE_LATEST)

    return app


def main():
    import uvicorn

    from .backend import DiffusersBackend
    from .quality import ClipScorer

    uvicorn.run(create_app(DiffusersBackend(), Registry(), ClipScorer()), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
