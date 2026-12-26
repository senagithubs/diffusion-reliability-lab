"""Which version is live. A JSON file, replaced atomically, read by the service on every request."""
import json
import os
import threading
from pathlib import Path

from .config import BASELINE, GenConfig


class Registry:
    def __init__(self, path: str | Path = "registry.json"):
        self.path = Path(path)
        self._lock = threading.Lock()
        if not self.path.exists():
            self._write([BASELINE.to_dict()])

    def _read(self) -> list[dict]:
        return json.loads(self.path.read_text())["versions"]

    def _write(self, versions: list[dict]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"versions": versions}, indent=2))
        os.replace(tmp, self.path)

    def active(self) -> GenConfig:
        return GenConfig(**self._read()[-1])

    def promote(self, cfg: GenConfig) -> None:
        with self._lock:
            self._write(self._read() + [cfg.to_dict()])

    def rollback(self, from_version: str | None = None) -> bool:
        """Drop the live version. No-op if it is the only one, or no longer `from_version`."""
        with self._lock:
            versions = self._read()
            if len(versions) < 2 or (from_version and versions[-1]["version"] != from_version):
                return False
            self._write(versions[:-1])
            return True
