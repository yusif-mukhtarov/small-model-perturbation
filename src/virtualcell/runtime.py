"""Runtime paths shared by the training and evaluation stages."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

RUN_DIR_ENV = "VIRTUALCELL_RUN_DIR"
MANIFEST_ENV = "VIRTUALCELL_MANIFEST"


@dataclass(frozen=True)
class RuntimePaths:
    """Filesystem locations for one canonical run."""

    root: Path

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def manifest(self) -> Path:
        value = os.environ.get(MANIFEST_ENV)
        if not value:
            raise RuntimeError(
                f"{MANIFEST_ENV} is not set. Run stages through the virtualcell CLI."
            )
        return Path(value).expanduser().resolve()

    def create(self) -> None:
        self.cache.mkdir(parents=True, exist_ok=True)
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.results.mkdir(parents=True, exist_ok=True)


def runtime_paths() -> RuntimePaths:
    """Return the active run paths from the environment."""

    value = os.environ.get(RUN_DIR_ENV)
    if not value:
        raise RuntimeError(
            f"{RUN_DIR_ENV} is not set. Run stages through the virtualcell CLI."
        )
    paths = RuntimePaths(Path(value).expanduser().resolve())
    paths.create()
    return paths
