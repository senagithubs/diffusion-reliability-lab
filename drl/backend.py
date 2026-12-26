"""Image generators. The service only needs generate(prompt, seed, cfg) -> HxWx3 floats in [0, 1]."""
from typing import Protocol

import numpy as np

from .config import GenConfig


class Backend(Protocol):
    def generate(self, prompt: str, seed: int, cfg: GenConfig) -> np.ndarray: ...


class DiffusersBackend:
    """A Stable Diffusion family pipeline loaded from a local folder with diffusers."""

    def __init__(self, path: str = "models/sd-turbo", device: str | None = None):
        import torch
        from diffusers import AutoPipelineForText2Image

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.pipe = AutoPipelineForText2Image.from_pretrained(
            path, dtype=dtype, variant="fp16", local_files_only=True
        ).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self._noise = 0.0
        self._clean: dict = {}

    def prepare(self, cfg: GenConfig) -> None:
        """Apply or undo injected weight noise, so it is never part of the measured latency."""
        if cfg.unet_noise == self._noise:
            return
        params = dict(self.pipe.unet.up_blocks.named_parameters())
        with self.torch.no_grad():
            for name, saved in self._clean.items():
                params[name].copy_(saved)
            self._clean = {}
            if cfg.unet_noise:
                rng = self.torch.Generator("cpu").manual_seed(0)
                for name, p in params.items():
                    if p.ndim < 2:
                        continue
                    self._clean[name] = p.detach().to("cpu", copy=True)
                    noise = self.torch.randn(p.shape, generator=rng) * p.float().std().item() * cfg.unet_noise
                    p.add_(noise.to(p.device, p.dtype))
        self._noise = cfg.unet_noise

    def generate(self, prompt: str, seed: int, cfg: GenConfig) -> np.ndarray:
        self.prepare(cfg)
        out = self.pipe(
            prompt,
            num_inference_steps=cfg.steps,
            guidance_scale=cfg.guidance_scale,
            height=cfg.size,
            width=cfg.size,
            generator=self.torch.Generator("cpu").manual_seed(seed),
            output_type="np",
        )
        return out.images[0]


class FakeBackend:
    """Fast stand-in for tests. `faults` maps a version name to 'error', 'nan', 'blank' or 'noise'."""

    def __init__(self, faults: dict[str, str] | None = None):
        self.faults = faults or {}
        self.calls = 0

    def generate(self, prompt: str, seed: int, cfg: GenConfig) -> np.ndarray:
        self.calls += 1
        rng = np.random.default_rng(seed)
        fault = self.faults.get(cfg.version)
        shape = (64, 64, 3)
        if fault == "error":
            raise RuntimeError("injected backend error")
        if fault == "nan":
            return np.full(shape, np.nan, dtype=np.float32)
        if fault == "blank":
            return np.zeros(shape, dtype=np.float32)
        if fault == "noise":
            return rng.random(shape, dtype=np.float32)
        ramp = np.linspace(0, 1, 64, dtype=np.float32)
        img = np.stack([np.tile(ramp, (64, 1))] * 3, axis=-1)
        return np.clip(img + rng.normal(0, 0.01, shape), 0, 1).astype(np.float32)
