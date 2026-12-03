"""Orchestration for the single published VirtualCell method."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import scanpy as sc

from virtualcell.configuration import DatasetManifest
from virtualcell.runtime import MANIFEST_ENV, RUN_DIR_ENV, RuntimePaths

FITTING_STAGES = (
    "virtualcell.core.de_probability_cv",
    "virtualcell.core.de_probability",
    "virtualcell.core.de_count",
    "virtualcell.core.direct_neural",
)


def sha256(path: Path) -> str:
    """Hash one release artifact."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class CanonicalPipeline:
    """Prepare and fit the exact model described in the paper."""

    def __init__(self, manifest_path: Path, run_directory: Path):
        self.source_manifest_path = manifest_path.expanduser().resolve()
        self.manifest = DatasetManifest.load(self.source_manifest_path)
        self.paths = RuntimePaths(run_directory.expanduser().resolve())
        self.paths.create()
        self.resolved_manifest_path = self.paths.root / "resolved_manifest.json"

    def prepare(self, *, force: bool = False) -> None:
        """Derive external fingerprints, KOLF rows, DE labels, and H1 cache."""

        resolved = self._base_training_manifest()
        profile_path = self.paths.cache / "external.npz"
        if force or not profile_path.exists():
            self._run_module(
                "virtualcell.core.profiles",
                "--manifest",
                self.resolved_manifest_path,
                "--out-dir",
                self.paths.cache,
                initial_manifest=resolved,
            )
        resolved["external_profiles"] = str(profile_path)
        self._write_resolved(resolved)

        kolf_path = self.paths.cache / "kolf_rows.npz"
        if self.manifest.kolf_profiles is not None:
            if force or not kolf_path.exists():
                shutil.copyfile(self.manifest.kolf_profiles, kolf_path)
                print(f"[prepare] copied declared KOLF profiles to {kolf_path}")
        elif force or not kolf_path.exists():
            targets_path = self.paths.root / "kolf_targets.txt"
            targets_path.write_text("\n".join(self._all_target_names()) + "\n")
            self._run_module(
                "virtualcell.core.kolf",
                "--h1",
                self.manifest.h1_training_cells,
                "--targets",
                targets_path,
                "--out",
                kolf_path,
            )
        resolved["kolf_profiles"] = str(kolf_path)
        self._write_resolved(resolved)

        label_args = ["--force"] if force else []
        self._run_module("virtualcell.core.de_labels", *label_args)
        training_args = ["--force"] if force else []
        self._run_module("virtualcell.core.training_data", *training_args)

    def train(self, *, force_prepare: bool = False) -> Path:
        """Prepare inputs and fit all final response and DE heads."""

        self.prepare(force=force_prepare)
        for module in FITTING_STAGES:
            self._run_module(module)
        products = {
            "method": "canonical_external_kolf_hybrid",
            "delta": str(self.paths.artifacts / "delta_canonical.npz"),
            "de_probability": str(
                self.paths.artifacts / "de_probability_kolf_kernel_final.npz"
            ),
            "de_count": str(self.paths.artifacts / "de_count_prediction.npz"),
            "response_mode": "topk_graded",
            "response_count_scale": 4.0,
            "response_topk_min": 0.1,
            "checksums": {},
        }
        for name in ("delta", "de_probability", "de_count"):
            products["checksums"][name] = sha256(Path(products[name]))
        path = self.paths.root / "products.json"
        path.write_text(json.dumps(products, indent=2) + "\n")
        print(json.dumps(products, indent=2))
        return path

    def evaluate(self, split: str, *, response_seed: int = 0) -> Path:
        """Evaluate a fitted run on validation, test, or both."""

        if split == "both":
            self.evaluate("validation", response_seed=response_seed)
            return self.evaluate("test", response_seed=response_seed)
        products = self._products()
        result_directory = self.paths.results / f"{split}_seed{response_seed}"
        self._run_module(
            "virtualcell.core.evaluation",
            "--delta",
            products["delta"],
            "--split",
            split,
            "--real-data",
            self.manifest.scoring_path(split),
            "--out-dir",
            result_directory,
            "--de-probability",
            products["de_probability"],
            "--de-count",
            products["de_count"],
            "--response-seed",
            str(response_seed),
            "--target-column",
            self.manifest.target_column,
            "--batch-column",
            self.manifest.batch_column,
            "--control-label",
            self.manifest.control_label,
        )
        return result_directory / "summary.json"

    def _base_training_manifest(self) -> dict:
        value = self.manifest.training_dict()
        self._write_resolved(value)
        return value

    def _write_resolved(self, value: dict) -> None:
        self.resolved_manifest_path.write_text(json.dumps(value, indent=2) + "\n")

    def _environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        environment[RUN_DIR_ENV] = str(self.paths.root)
        environment[MANIFEST_ENV] = str(self.resolved_manifest_path)
        environment.setdefault("PYTHONHASHSEED", "0")
        return environment

    def _run_module(
        self,
        module: str,
        *arguments: object,
        initial_manifest: dict | None = None,
    ) -> None:
        if initial_manifest is not None:
            self._write_resolved(initial_manifest)
        command = [sys.executable, "-u", "-m", module, *map(str, arguments)]
        print("+", " ".join(command), flush=True)
        subprocess.run(command, check=True, env=self._environment())

    def _all_target_names(self) -> list[str]:
        names: list[str] = []
        for path in (self.manifest.validation_targets, self.manifest.test_targets):
            frame = pd.read_csv(path)
            column = (
                self.manifest.target_column
                if self.manifest.target_column in frame
                else frame.columns[0]
            )
            names.extend(frame[column].dropna().astype(str))
        training = sc.read_h5ad(self.manifest.h1_training_cells, backed="r")
        column = (
            self.manifest.target_column
            if self.manifest.target_column in training.obs
            else "gene"
        )
        names.extend(training.obs[column].dropna().astype(str))
        del training
        return sorted(set(names) - {self.manifest.control_label})

    def _products(self) -> dict:
        path = self.paths.root / "products.json"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} does not exist. Run `virtualcell train` first."
            )
        return json.loads(path.read_text())
