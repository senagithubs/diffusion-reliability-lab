"""Compare a candidate with the live version on the same prompts and seeds, then decide."""
import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import GenConfig
from .quality import check_image

PROMPTS = [
    "a red bicycle leaning against a brick wall", "a bowl of ramen with a soft boiled egg",
    "a lighthouse on a cliff at sunset", "a black cat sleeping on a blue sofa",
    "a wooden cabin in a snowy forest", "a yellow taxi on a rainy city street",
    "a glass of orange juice on a white table", "a portrait of an old fisherman, oil painting",
    "a hot air balloon over green hills", "a robot reading a book in a library",
    "a bouquet of tulips in a glass vase", "an astronaut riding a horse on the moon",
    "a sailing boat on a calm sea", "a stack of pancakes with blueberries",
    "a medieval castle on a hill, watercolor", "a golden retriever puppy on grass",
]


@dataclass(frozen=True)
class Gates:
    max_bad_rate_increase: float = 0.0
    max_p95_ratio: float = 1.25
    max_clip_drop: float = 1.0  # non-inferiority margin, in CLIP points


@dataclass
class Samples:
    latency: list[float] = field(default_factory=list)
    clip: list[float] = field(default_factory=list)  # NaN where the image was broken
    bad: list[bool] = field(default_factory=list)

    def summary(self) -> dict:
        ok = [c for c in self.clip if not np.isnan(c)]
        return {
            "n": len(self.bad),
            "bad_rate": round(float(np.mean(self.bad)), 3),
            "p50_s": round(float(np.percentile(self.latency, 50)), 3) if self.latency else None,
            "p95_s": round(float(np.percentile(self.latency, 95)), 3) if self.latency else None,
            "clip_mean": round(float(np.mean(ok)), 2) if ok else None,
        }


def run_pairs(backend, scorer, base: GenConfig, cand: GenConfig, prompts, seeds, on_image=None):
    out = {base.version: Samples(), cand.version: Samples()}
    prepare = getattr(backend, "prepare", lambda cfg: None)
    for cfg in (base, cand):  # warm-up, not recorded
        try:
            backend.generate(prompts[0], 0, cfg)
        except Exception:
            pass
    pairs = [(p, s) for p in prompts for s in seeds]
    for i, (prompt, seed) in enumerate(pairs):
        order = (base, cand) if i % 2 == 0 else (cand, base)  # alternate, so drift hits both equally
        for cfg in order:
            s = out[cfg.version]
            prepare(cfg)
            start = time.perf_counter()
            try:
                img = backend.generate(prompt, seed, cfg)
                s.latency.append(time.perf_counter() - start)
                bad = bool(check_image(img))
            except Exception:
                img, bad = None, True
            s.bad.append(bad)
            s.clip.append(float("nan") if bad else scorer.score(prompt, img))
            if on_image and img is not None:
                on_image(cfg, i, prompt, img)
    return out[base.version], out[cand.version]


def clip_diff_ci(base: Samples, cand: Samples, n_boot: int = 5000, seed: int = 0):
    """Mean paired CLIP difference (candidate - base) with a bootstrap 95% interval."""
    diff = np.array(cand.clip) - np.array(base.clip)
    diff = diff[~np.isnan(diff)]
    if len(diff) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, (n_boot, len(diff))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def decide(base: Samples, cand: Samples, gates: Gates = Gates()) -> dict:
    b, c = base.summary(), cand.summary()
    reasons = []
    if c["bad_rate"] > b["bad_rate"] + gates.max_bad_rate_increase:
        reasons.append(f"bad image rate {c['bad_rate']:.0%} vs {b['bad_rate']:.0%}")
    if b["p95_s"] and c["p95_s"] and c["p95_s"] / b["p95_s"] > gates.max_p95_ratio:
        reasons.append(f"p95 latency {c['p95_s'] / b['p95_s']:.2f}x the live version")
    ci = clip_diff_ci(base, cand)
    if ci is None:
        reasons.append("not enough valid image pairs to compare quality")
    elif ci[1] < -gates.max_clip_drop:
        reasons.append(f"CLIP change {ci[0]:+.2f} (95% CI {ci[1]:+.2f} to {ci[2]:+.2f})")
    return {"promote": not reasons, "reasons": reasons, "base": b, "candidate": c,
            "clip_diff": None if ci is None else [round(x, 2) for x in ci]}


def main():
    from .backend import DiffusersBackend
    from .quality import ClipScorer
    from .registry import Registry

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", required=True)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--guidance", type=float, default=0.0)
    ap.add_argument("--unet-noise", type=float, default=0.0, help="fault injection")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--apply", action="store_true", help="promote the candidate if every gate passes")
    a = ap.parse_args()

    registry = Registry()
    base = registry.active()
    cand = GenConfig(a.version, a.steps, a.guidance, base.size, a.unet_noise)
    if cand.version == base.version:
        ap.error("the candidate needs a different version name from the live one")
    result = decide(*run_pairs(DiffusersBackend(), ClipScorer(), base, cand, PROMPTS, range(a.seeds)))
    if a.apply and result["promote"]:
        registry.promote(cand)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/canary_{cand.version}.json").write_text(json.dumps({"config": cand.to_dict(), **result}, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
