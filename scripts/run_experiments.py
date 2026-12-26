"""Run the real model through the canary gates and the HTTP service. Writes results/*.json and one image sheet."""
import argparse
import json
import platform
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import torch
import uvicorn
from PIL import Image

from drl.backend import DiffusersBackend
from drl.canary import PROMPTS, decide, run_pairs
from drl.config import BASELINE, GenConfig
from drl.quality import ClipScorer
from drl.registry import Registry
from drl.service import create_app

CANDIDATES = [
    GenConfig("same-settings"),  # control: must pass
    GenConfig("steps-2", steps=2),
    GenConfig("guidance-7.5", guidance_scale=7.5),  # SD-Turbo is meant to run without guidance
    GenConfig("noise-0.3", unet_noise=0.3),  # injected weight damage
    GenConfig("noise-1.0", unet_noise=1.0),
]
OUT = Path("results")


def canaries(backend, scorer, seeds):
    rows, sheet = [], {}

    def keep(cfg, i, prompt, img):
        if i < 4 * seeds and i % seeds == 0:
            sheet.setdefault(cfg.version, {})[i // seeds] = img

    for cand in CANDIDATES:
        r = decide(*run_pairs(backend, scorer, BASELINE, cand, PROMPTS, range(seeds), keep))
        rows.append({"config": cand.to_dict(), **r})
        print(cand.version, "PROMOTE" if r["promote"] else "REJECT", r["reasons"], r["candidate"], r["clip_diff"], flush=True)
    (OUT / "canaries.json").write_text(json.dumps(rows, indent=2))
    names = ["baseline"] + [c.version for c in CANDIDATES[1:]]
    grid = np.concatenate([np.concatenate([np.nan_to_num(sheet[n][k]) for k in range(4)], axis=1) for n in names])
    im = Image.fromarray((grid * 255).round().astype("uint8"))
    im.resize((im.width // 2, im.height // 2)).save(OUT / "samples.jpg", quality=88)


def service(backend, scorer, port=8765):
    """Load the service over HTTP, then make a bad version live and count requests until it is rolled back."""
    reg = Registry(Path(tempfile.mkdtemp()) / "registry.json")
    server = uvicorn.Server(uvicorn.Config(create_app(backend, reg, scorer), port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120)

    def call(i):
        start = time.perf_counter()
        r = client.post("/v1/generate", json={"prompt": PROMPTS[i % len(PROMPTS)], "seed": i})
        return r.status_code, time.perf_counter() - start, r.headers.get("x-model-version")

    call(0)
    result = {}
    for workers, n in ((1, 20), (4, 40), (12, 60)):
        start = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            res = list(pool.map(call, range(n)))
        ok = [t for code, t, _ in res if code == 200]
        result[f"concurrency_{workers}"] = {
            "requests": n, "ok": len(ok), "rejected_429": sum(c == 429 for c, *_ in res),
            "other_errors": sum(c not in (200, 429) for c, *_ in res),
            "p50_s": round(float(np.percentile(ok, 50)), 3), "p95_s": round(float(np.percentile(ok, 95)), 3),
            "images_per_s": round(len(ok) / (time.perf_counter() - start), 2),
        }
        print(workers, result[f"concurrency_{workers}"], flush=True)

    real = backend.generate  # simulate a release whose decoder returns NaN, as half-precision overflow does
    backend.generate = lambda p, s, cfg: real(p, s, cfg) * (np.nan if cfg.version == "broken" else 1)
    reg.promote(GenConfig("broken"))
    log = [call(i) for i in range(12)]
    backend.generate = real
    result["rollback_drill"] = {
        "failed_requests_before_rollback": sum(c != 200 for c, *_ in log),
        "served_by_after": log[-1][2], "statuses": [c for c, *_ in log],
        "broken_images_returned_as_success": sum(c == 200 and v == "broken" for c, _, v in log),
    }
    print(result["rollback_drill"], flush=True)
    server.should_exit = True
    (OUT / "service.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--only", choices=["canaries", "service"])
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    backend, scorer = DiffusersBackend(), ClipScorer()
    (OUT / "environment.json").write_text(json.dumps({
        "machine": platform.machine(), "system": platform.platform(), "device": backend.device,
        "torch": torch.__version__, "prompts": len(PROMPTS), "seeds": a.seeds}, indent=2))
    if a.only != "service":
        canaries(backend, scorer, a.seeds)
    if a.only != "canaries":
        service(backend, scorer)
