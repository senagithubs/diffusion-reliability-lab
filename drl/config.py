"""A model version is a named set of generation settings."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GenConfig:
    version: str
    steps: int = 1
    guidance_scale: float = 0.0
    size: int = 512
    # Fault injection for experiments only: relative noise added to UNet up-block weights.
    unet_noise: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


BASELINE = GenConfig(version="baseline")
