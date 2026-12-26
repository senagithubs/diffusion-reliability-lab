import threading

from fastapi.testclient import TestClient

from drl.backend import FakeBackend
from drl.config import GenConfig
from drl.registry import Registry
from drl.service import RollbackGuard, create_app

CAND = GenConfig("cand")


def client(tmp_path, backend=None, promote=None, **kw):
    reg = Registry(tmp_path / "r.json")
    if promote:
        reg.promote(promote)
    return TestClient(create_app(backend or FakeBackend(), reg, **kw)), reg


def post(c, prompt="a cat", **kw):
    return c.post("/v1/generate", json={"prompt": prompt, **kw})


def test_returns_png_and_same_seed_is_reproducible(tmp_path):
    c, _ = client(tmp_path)
    a, b = post(c, seed=7), post(c, seed=7)
    assert a.status_code == 200 and a.content[:4] == b"\x89PNG" and a.content == b.content
    assert a.headers["x-model-version"] == "baseline" and a.headers["x-seed"] == "7"


def test_input_is_validated(tmp_path):
    c, _ = client(tmp_path)
    assert post(c, prompt="").status_code == 422
    assert post(c, prompt="x" * 301).status_code == 422
    assert post(c, seed=-1).status_code == 422


def test_broken_image_is_never_returned_as_success(tmp_path):
    c, _ = client(tmp_path, FakeBackend({"baseline": "nan"}))
    r = post(c)
    assert r.status_code == 502 and "non_finite" in r.text
    m = c.get("/metrics").text
    assert 'drl_failed_attempts_total{reason="non_finite",version="baseline"} 2.0' in m
    assert 'drl_requests_total{outcome="failed",version="baseline"} 1.0' in m


def test_one_bad_seed_is_retried(tmp_path):
    class BadSeed(FakeBackend):
        def generate(self, prompt, seed, cfg):
            img = super().generate(prompt, seed, cfg)
            return img * 0 if seed == 5 else img

    c, _ = client(tmp_path, BadSeed())
    r = post(c, seed=5)
    assert r.status_code == 200 and r.headers["x-seed"] == "6"


def test_bad_version_is_rolled_back_automatically(tmp_path):
    c, reg = client(tmp_path, FakeBackend({"cand": "blank"}), promote=CAND, guard=RollbackGuard(min_samples=4))
    codes = [post(c).status_code for _ in range(4)]
    assert codes == [502, 502, 200, 200]  # 2 attempts per failed request, so request 2 reaches 4 samples
    assert reg.active().version == "baseline"
    assert 'drl_rollbacks_total{from_version="cand"} 1.0' in c.get("/metrics").text


def test_last_version_is_kept_even_if_bad(tmp_path):
    c, reg = client(tmp_path, FakeBackend({"baseline": "error"}), guard=RollbackGuard(min_samples=2))
    assert post(c).status_code == 502
    assert reg.active().version == "baseline"


def test_full_queue_is_rejected(tmp_path):
    started, release = threading.Event(), threading.Event()

    class Slow(FakeBackend):
        def generate(self, prompt, seed, cfg):
            started.set()
            release.wait(5)
            return super().generate(prompt, seed, cfg)

    c, _ = client(tmp_path, Slow(), max_queue=0)
    first = {}
    t = threading.Thread(target=lambda: first.update(code=post(c).status_code))
    t.start()
    assert started.wait(5)
    second = post(c)
    release.set()
    t.join()
    assert second.status_code == 429 and second.headers["retry-after"] == "2"
    assert first["code"] == 200
    assert post(c).status_code == 200  # the slot was given back
