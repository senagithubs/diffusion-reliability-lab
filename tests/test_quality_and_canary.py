import numpy as np
import pytest

from drl.backend import FakeBackend
from drl.canary import Samples, clip_diff_ci, decide, run_pairs
from drl.config import BASELINE, GenConfig
from drl.quality import check_image
from drl.registry import Registry

CAND = GenConfig("cand", steps=2)


class FakeScorer:
    def score(self, prompt, img):
        return 30.0


@pytest.mark.parametrize("fault,expected", [(None, []), ("nan", ["non_finite"]), ("blank", ["blank"]), ("noise", ["noise"])])
def test_check_image(fault, expected):
    img = FakeBackend({"baseline": fault} if fault else {}).generate("x", 1, BASELINE)
    assert check_image(img) == expected


def samples(clip, latency=1.0, bad=None):
    return Samples([latency] * len(clip), list(clip), bad or [False] * len(clip))


def test_equal_candidate_is_promoted():
    assert decide(samples([30, 31, 32]), samples([30, 31, 32]))["promote"]


def test_quality_drop_is_rejected():
    r = decide(samples([30, 31, 32, 33]), samples([25, 26, 27, 28]))
    assert not r["promote"] and "CLIP" in r["reasons"][0]


def test_slow_candidate_is_rejected():
    r = decide(samples([30] * 4, 1.0), samples([30] * 4, 1.5))
    assert not r["promote"] and "latency" in r["reasons"][0]


def test_uncertain_quality_is_rejected():
    """The mean is unchanged but the interval is too wide to rule out a real drop."""
    r = decide(samples([30] * 4), samples([20, 40, 22, 38]))
    assert not r["promote"]


def test_broken_pairs_are_left_out_of_clip_but_counted_as_bad():
    nan = float("nan")
    base, cand = samples([30, 30, 30]), samples([30, nan, 30], bad=[False, True, False])
    assert clip_diff_ci(base, cand)[0] == 0
    assert "bad image rate" in decide(base, cand)["reasons"][0]


@pytest.mark.parametrize("fault", ["error", "nan", "blank", "noise"])
def test_faulty_candidate_never_passes(fault):
    r = decide(*run_pairs(FakeBackend({"cand": fault}), FakeScorer(), BASELINE, CAND, ["a", "b"], [0, 1]))
    assert not r["promote"] and r["candidate"]["bad_rate"] == 1.0


def test_run_pairs_uses_same_prompts_and_seeds():
    seen = []

    class Spy(FakeBackend):
        def generate(self, prompt, seed, cfg):
            seen.append((cfg.version, prompt, seed))
            return super().generate(prompt, seed, cfg)

    run_pairs(Spy(), FakeScorer(), BASELINE, CAND, ["a", "b"], [0, 1])
    recorded = seen[2:]
    assert sorted(x[1:] for x in recorded if x[0] == "baseline") == sorted(x[1:] for x in recorded if x[0] == "cand")


def test_registry_promote_and_rollback(tmp_path):
    reg = Registry(tmp_path / "r.json")
    assert not reg.rollback()  # nothing to go back to
    reg.promote(CAND)
    assert Registry(tmp_path / "r.json").active() == CAND  # survives a restart
    assert not reg.rollback("someone-else")
    assert reg.rollback("cand") and reg.active() == BASELINE
