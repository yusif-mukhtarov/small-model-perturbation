"""Download and prepare every dataset used by the published model."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RESOURCE_DIRECTORY = Path(__file__).resolve().parent / "resources"


@dataclass(frozen=True)
class DataSource:
    """One immutable source file in the public data registry."""

    identifier: str
    dataset: str
    cell_line: str
    role: str
    url: str
    relative_path: Path
    size: int
    citation_url: str
    md5: str | None = None
    processed_path: Path | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> DataSource:
        return cls(
            identifier=str(value["id"]),
            dataset=str(value["dataset"]),
            cell_line=str(value["cell_line"]),
            role=str(value["role"]),
            url=str(value["url"]),
            relative_path=Path(value["relative_path"]),
            size=int(value["size"]),
            citation_url=str(value["citation_url"]),
            md5=(str(value["md5"]) if value.get("md5") else None),
            processed_path=(
                Path(value["processed_path"]) if value.get("processed_path") else None
            ),
        )


class DatasetDownloader:
    """Resumable downloader and deterministic input-manifest builder."""

    def __init__(self, data_directory: Path):
        self.data_directory = data_directory.expanduser().resolve()
        registry = json.loads((RESOURCE_DIRECTORY / "data_sources.json").read_text())
        self.sources = tuple(DataSource.from_dict(item) for item in registry["files"])
        self.kolf_rows = registry["kolf_rows"]

    def download_all(self, *, dry_run: bool = False, convert: bool = True) -> Path:
        """Download every source, convert Jiang files, and write the manifest."""

        self.data_directory.mkdir(parents=True, exist_ok=True)
        print(
            f"[data] {len(self.sources)} files; approximately "
            f"{sum(item.size for item in self.sources) / 1e9:.1f} GB to download"
        )
        for source in self.sources:
            destination = self.data_directory / source.relative_path
            if dry_run:
                print(f"[data] {source.identifier}: {source.url} -> {destination}")
                continue
            self._download(source, destination)
        if dry_run:
            print(
                "[data] kolf_profiles: row-wise download from "
                "https://y-doctor.github.io/KOLF2.1J_Perturbation_Cell_Atlas "
                f"-> {self.data_directory / 'processed/kolf/kolf_rows.npz'}"
            )
            print(
                "[data] esm2_features: bundled organizer-provided 300-target subset "
                f"-> {self.data_directory / 'processed/esm2/esm2_vcc300.pt'}"
            )
            return self.data_directory / "manifest.json"
        if convert:
            self._convert_jiang()
        self._rechunk_jiang()
        self._prepare_kolf()
        self._prepare_embeddings()
        return self.write_manifest()

    def verify(self) -> None:
        """Verify sizes and available checksums without downloading."""

        failures: list[str] = []
        for source in self.sources:
            path = self.data_directory / source.relative_path
            if not path.exists():
                failures.append(f"missing {source.identifier}: {path}")
                continue
            if path.stat().st_size != source.size:
                failures.append(
                    f"wrong size for {source.identifier}: "
                    f"{path.stat().st_size} != {source.size}"
                )
                continue
            if source.md5 and self._checksum(path, "md5") != source.md5:
                failures.append(f"checksum mismatch for {source.identifier}: {path}")
        for source in self.sources:
            if source.processed_path:
                path = self.data_directory / source.processed_path
                if not path.exists():
                    failures.append(
                        f"missing converted file for {source.identifier}: {path}"
                    )
        kolf_path = self.data_directory / "processed" / "kolf" / "kolf_rows.npz"
        if not kolf_path.exists():
            failures.append(f"missing derived KOLF2.1J profiles: {kolf_path}")
        elif self._kolf_content_sha256(kolf_path) != self.kolf_rows["content_sha256"]:
            failures.append(
                f"KOLF2.1J profiles differ from the rows of the recorded runs "
                f"({self.kolf_rows['atlas']}): {kolf_path}. Delete the file and run "
                "`virtualcell download` again. A repeated mismatch means the atlas "
                "site no longer serves the data the recorded runs used."
            )
        embeddings = self.data_directory / "processed" / "esm2" / "esm2_vcc300.pt"
        if not embeddings.exists():
            failures.append(f"missing bundled ESM2 target features: {embeddings}")
        elif (
            self._checksum(embeddings, "sha256")
            != "ed9a69acab0cadc3db5bb0f08e6ba1d83be79183e762b19cb2b87eae11f3d9f9"
        ):
            failures.append(
                f"checksum mismatch for bundled ESM2 features: {embeddings}"
            )
        if failures:
            raise RuntimeError(
                "Dataset verification failed:\n  " + "\n  ".join(failures)
            )

    def write_manifest(self) -> Path:
        """Write the only supported model-input manifest."""

        local = {
            source.identifier: self.data_directory / source.relative_path
            for source in self.sources
        }
        processed = {
            source.identifier: self.data_directory / source.processed_path
            for source in self.sources
            if source.processed_path is not None
        }
        embeddings = self.data_directory / "processed" / "esm2" / "esm2_vcc300.pt"
        if not embeddings.exists():
            raise FileNotFoundError(
                f"Prepared ESM2 features are missing: {embeddings}. "
                "Run `virtualcell download` to populate the data directory."
            )
        manifest = {
            "h1_training_cells": str(local["h1_training"]),
            "validation_cells": str(local["h1_validation"]),
            "test_cells": str(local["h1_test"]),
            "validation_targets": str(local["h1_validation_targets"]),
            "test_targets": str(local["h1_test_targets"]),
            "gene_embeddings": str(embeddings),
            "kolf_profiles": str(
                self.data_directory / "processed" / "kolf" / "kolf_rows.npz"
            ),
            "external_profiles": {
                "local_h5ads": [
                    str(processed[name])
                    for name in (
                        "jiang_ifng",
                        "jiang_ifnb",
                        "jiang_tnfa",
                        "jiang_ins",
                        "jiang_tgfb",
                    )
                ],
                "count_h5ads": [
                    str(local[name])
                    for name in (
                        "replogle_k562_gwps",
                        "replogle_k562_essential",
                        "replogle_rpe1",
                    )
                ],
            },
            "target_column": "target_gene",
            "batch_column": "batch",
            "control_label": "non-targeting",
        }
        path = self.data_directory / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[data] wrote {path}")
        return path

    def _download(self, source: DataSource, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if (
            destination.exists()
            and destination.stat().st_size == source.size
            and (source.md5 is None or self._checksum(destination, "md5") == source.md5)
        ):
            print(f"[data] present: {source.identifier}")
            return
        partial = destination.with_suffix(destination.suffix + ".part")
        offset = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(source.url)
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        print(
            f"[data] downloading {source.identifier} "
            f"({source.size / 1e9:.2f} GB, resume={offset / 1e9:.2f} GB)"
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                status = getattr(response, "status", None)
                if offset and status != 206:
                    offset = 0
                    partial.unlink(missing_ok=True)
                mode = "ab" if offset else "wb"
                started = time.monotonic()
                written = offset
                with partial.open(mode) as output:
                    while True:
                        block = response.read(8 << 20)
                        if not block:
                            break
                        output.write(block)
                        written += len(block)
                        elapsed = max(time.monotonic() - started, 1e-6)
                        print(
                            f"\r[data] {source.identifier}: "
                            f"{written / source.size:6.1%} "
                            f"({(written - offset) / elapsed / 1e6:.1f} MB/s)",
                            end="",
                            flush=True,
                        )
                print()
        except (urllib.error.URLError, TimeoutError) as error:
            raise RuntimeError(
                f"Could not download {source.identifier} from {source.url}.\n"
                f"Dataset: {source.dataset}\nCell line/context: {source.cell_line}\n"
                f"Landing page: {source.citation_url}\n"
                f"The partial file is retained at {partial} for resume."
            ) from error
        if partial.stat().st_size != source.size:
            raise RuntimeError(
                f"Incomplete download for {source.identifier}: "
                f"{partial.stat().st_size} != {source.size}"
            )
        if source.md5 and self._checksum(partial, "md5") != source.md5:
            raise RuntimeError(f"Checksum mismatch for {source.identifier}: {partial}")
        partial.replace(destination)

    def _convert_jiang(self) -> None:
        output_directory = self.data_directory / "processed" / "jiang"
        expected = [
            self.data_directory / source.processed_path
            for source in self.sources
            if source.processed_path is not None
        ]
        if all(path.exists() for path in expected):
            print("[data] Jiang H5AD conversions are present")
            return
        rscript = shutil.which("Rscript")
        if not rscript:
            raise RuntimeError(
                "Rscript is required once to convert the five public Jiang Seurat "
                "objects to H5AD. The downloads are complete. Install R >= 4.5 with "
                "Seurat, SingleCellExperiment, rhdf5 and anndataR, or run the conversion in "
                "the R container (see docs/DATASETS.md), then rerun `virtualcell "
                "download`; it resumes without downloading again."
            )
        command = [
            rscript,
            str(RESOURCE_DIRECTORY / "convert_jiang.R"),
            str(self.data_directory / "raw" / "jiang"),
            str(output_directory),
        ]
        print("+", " ".join(command))
        subprocess.run(command, check=True)

    def _rechunk_jiang(self) -> None:
        """Rewrite converted Jiang files that anndataR stored as one HDF5 chunk.

        anndataR writes the sparse matrix of each file as a single chunk of
        several gigabytes, so every block read decompresses the whole matrix and
        profile extraction slows to about 45 minutes per file. Rewriting the file
        with anndata's default layout keeps the content and removes that cost.
        """

        import anndata as ad
        import h5py

        for source in self.sources:
            if source.processed_path is None:
                continue
            path = self.data_directory / source.processed_path
            if not path.exists():
                continue
            with h5py.File(path, "r") as handle:
                matrix = handle["X"]
                values = matrix["data"] if isinstance(matrix, h5py.Group) else matrix
                chunks = values.chunks
            if chunks is None or math.prod(chunks) < 10_000_000:
                continue
            print(f"[data] rechunking {path.name} (HDF5 chunk shape {chunks})")
            started = time.monotonic()
            original = ad.read_h5ad(path)
            temporary = path.with_name(path.stem + ".rechunk.h5ad")
            original.write_h5ad(temporary)
            rewritten = ad.read_h5ad(temporary, backed="r")
            rows = min(500, original.n_obs)
            difference = abs(rewritten.X[:rows] - original.X[:rows])
            if rewritten.shape != original.shape or difference.max() != 0:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"rechunked copy of {path} does not match it")
            del rewritten, original
            temporary.replace(path)
            print(
                f"[data] rechunked {path.name} in {time.monotonic() - started:.0f} s"
            )

    def _prepare_kolf(self) -> None:
        """Download the 300 required KOLF rows into the dataset directory."""

        output = self.data_directory / "processed" / "kolf" / "kolf_rows.npz"
        if output.exists():
            print("[data] KOLF2.1J target profiles are present")
            return
        local = {
            source.identifier: self.data_directory / source.relative_path
            for source in self.sources
        }
        import pandas as pd
        import scanpy as sc

        names: set[str] = set()
        for key in ("h1_validation_targets", "h1_test_targets"):
            frame = pd.read_csv(local[key])
            column = "target_gene" if "target_gene" in frame else frame.columns[0]
            names.update(frame[column].dropna().astype(str))
        training = sc.read_h5ad(local["h1_training"], backed="r")
        column = "target_gene" if "target_gene" in training.obs else "gene"
        names.update(training.obs[column].dropna().astype(str))
        del training
        names.discard("non-targeting")

        targets = output.parent / "targets.txt"
        targets.parent.mkdir(parents=True, exist_ok=True)
        targets.write_text("\n".join(sorted(names)) + "\n")
        command = [
            sys.executable,
            "-u",
            "-m",
            "virtualcell.core.kolf",
            "--h1",
            str(local["h1_training"]),
            "--targets",
            str(targets),
            "--out",
            str(output),
        ]
        print("+", " ".join(command))
        subprocess.run(command, check=True)
        if self._kolf_content_sha256(output) != self.kolf_rows["content_sha256"]:
            print(
                "[data] warning: the KOLF2.1J rows differ from those of the recorded "
                f"runs ({self.kolf_rows['atlas']}). The atlas site may have changed; "
                "results can then differ from the paper and `verify-data` fails."
            )

    def _prepare_embeddings(self) -> None:
        """Copy the task-specific ESM2 subset into the self-contained data tree."""

        source = RESOURCE_DIRECTORY / "esm2_vcc300.pt"
        destination = self.data_directory / "processed" / "esm2" / "esm2_vcc300.pt"
        expected = "ed9a69acab0cadc3db5bb0f08e6ba1d83be79183e762b19cb2b87eae11f3d9f9"
        if destination.exists() and self._checksum(destination, "sha256") == expected:
            print("[data] bundled ESM2 target features are present")
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if self._checksum(destination, "sha256") != expected:
            raise RuntimeError(f"Bundled ESM2 checksum mismatch: {destination}")
        print(f"[data] copied bundled ESM2 target features to {destination}")

    def _kolf_content_sha256(self, path: Path) -> str:
        """Hash the stored KOLF arrays; the zip compression itself may vary."""

        digest = hashlib.sha256()
        with zipfile.ZipFile(path) as archive:
            for member in self.kolf_rows["members"]:
                digest.update(archive.read(member))
        return digest.hexdigest()

    @staticmethod
    def _checksum(path: Path, algorithm: str) -> str:
        digest = hashlib.new(algorithm)
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
