"""Typed configuration and dataset-manifest handling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetManifest:
    """Resolved paths for every input used by the published model."""

    h1_training_cells: Path
    validation_cells: Path
    test_cells: Path
    validation_targets: Path
    test_targets: Path
    gene_embeddings: Path
    external_local_h5ads: tuple[Path, ...]
    external_count_h5ads: tuple[Path, ...]
    kolf_profiles: Path | None = None
    target_column: str = "target_gene"
    batch_column: str = "batch"
    control_label: str = "non-targeting"

    @classmethod
    def load(cls, path: Path) -> DatasetManifest:
        """Load and validate a JSON manifest."""

        path = path.expanduser().resolve()
        raw = json.loads(path.read_text())
        base = path.parent

        def resolved(value: str) -> Path:
            candidate = Path(value).expanduser()
            return (
                candidate if candidate.is_absolute() else base / candidate
            ).resolve()

        external = raw.get("external_profiles", {})
        manifest = cls(
            h1_training_cells=resolved(raw["h1_training_cells"]),
            validation_cells=resolved(raw["validation_cells"]),
            test_cells=resolved(raw["test_cells"]),
            validation_targets=resolved(raw["validation_targets"]),
            test_targets=resolved(raw["test_targets"]),
            gene_embeddings=resolved(raw["gene_embeddings"]),
            external_local_h5ads=tuple(
                resolved(item) for item in external["local_h5ads"]
            ),
            external_count_h5ads=tuple(
                resolved(item) for item in external["count_h5ads"]
            ),
            kolf_profiles=(
                resolved(raw["kolf_profiles"]) if raw.get("kolf_profiles") else None
            ),
            target_column=str(raw.get("target_column", "target_gene")),
            batch_column=str(raw.get("batch_column", "batch")),
            control_label=str(raw.get("control_label", "non-targeting")),
        )
        manifest.validate_files()
        return manifest

    def validate_files(self) -> None:
        """Fail with a complete list of missing inputs."""

        required = {
            "h1_training_cells": self.h1_training_cells,
            "validation_cells": self.validation_cells,
            "test_cells": self.test_cells,
            "validation_targets": self.validation_targets,
            "test_targets": self.test_targets,
            "gene_embeddings": self.gene_embeddings,
        }
        required.update(
            {
                f"external_local_h5ads[{index}]": value
                for index, value in enumerate(self.external_local_h5ads)
            }
        )
        required.update(
            {
                f"external_count_h5ads[{index}]": value
                for index, value in enumerate(self.external_count_h5ads)
            }
        )
        if self.kolf_profiles is not None:
            required["kolf_profiles"] = self.kolf_profiles
        missing = [
            f"{name}: {value}" for name, value in required.items() if not value.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "The dataset manifest is incomplete:\n  " + "\n  ".join(missing)
            )

    def training_dict(self) -> dict[str, Any]:
        """Return the minimal mapping consumed by numerical stages."""

        return {
            "h1_training_cells": str(self.h1_training_cells),
            "gene_embeddings": str(self.gene_embeddings),
            "selection_targets": str(self.validation_targets),
            "prediction_targets": str(self.test_targets),
            "kolf_profiles": (
                str(self.kolf_profiles) if self.kolf_profiles is not None else None
            ),
            "target_column": self.target_column,
            "batch_column": self.batch_column,
            "control_label": self.control_label,
            "raw_profile_rows": {
                "external_local_h5ads": [
                    str(item) for item in self.external_local_h5ads
                ],
                "external_count_h5ads": [
                    str(item) for item in self.external_count_h5ads
                ],
            },
        }

    def scoring_path(self, split: str) -> Path:
        """Return the real-expression file for an evaluation split."""

        if split == "validation":
            return self.validation_cells
        if split == "test":
            return self.test_cells
        raise ValueError(f"unknown split: {split}")
