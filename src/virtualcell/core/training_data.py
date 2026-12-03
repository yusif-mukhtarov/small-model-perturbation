"""Build the compact, training-only numerical cache used by the final method.

Only measured H1 perturbations supervise the model. Validation and test files
contribute perturbation target names, never expression values. The sole external profile
is rebuilt by :mod:`virtualcell.core.profiles` from the eight declared screens.

Paper correspondence: Section 5.2, "Source profiles", and Appendix B.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch

from virtualcell.runtime import runtime_paths
from virtualcell.storage import LOG1P_COUNTS, matrix_storage

NORMALIZATION = "median_total_log1p_v1"


def log(*values: object) -> None:
    """Print a timestamped stage message."""

    print(f"[{time.strftime('%H:%M:%S')}]", *values, flush=True)


def _manifest() -> dict:
    return json.loads(runtime_paths().manifest.read_text())


def _target_names(value: str | list[str] | None, control: str) -> list[str]:
    """Resolve held-out perturbation target names from a manifest list or CSV."""

    if isinstance(value, list):
        return [str(item) for item in value if str(item) != control]
    if not value:
        return []
    frame = pd.read_csv(str(value))
    column = "target_gene" if "target_gene" in frame else frame.columns[0]
    return [
        str(item) for item in frame[column].dropna().unique() if str(item) != control
    ]


def _dense_counts(block, storage: str) -> np.ndarray:
    """Return a dense float64 count block from raw or log1p storage."""

    block = block.toarray() if hasattr(block, "toarray") else np.asarray(block)
    block = block.astype(np.float64)
    return np.expm1(block) if storage == LOG1P_COUNTS else block


def _median_total(adata, storage: str, chunk_size: int = 1024) -> float:
    """Median library size over cells with a positive total."""

    totals = np.empty(adata.n_obs, np.float64)
    for start in range(0, adata.n_obs, chunk_size):
        end = min(start + chunk_size, adata.n_obs)
        totals[start:end] = _dense_counts(adata.X[start:end], storage).sum(1)
    positive = totals[totals > 0]
    if not len(positive):
        raise ValueError("H1 training data contain no positive library totals")
    return float(np.median(positive))


def _normalized_rows(
    adata, indices: np.ndarray, target_sum: float, storage: str
) -> np.ndarray:
    counts = _dense_counts(adata.X[indices], storage)
    totals = counts.sum(1, keepdims=True)
    totals[totals == 0] = 1.0
    return np.log1p(counts * (target_sum / totals)).astype(np.float32)


def _load_external_profiles(panel: np.ndarray, path: Path) -> dict[str, np.ndarray]:
    source = np.load(path, allow_pickle=True)
    if list(map(str, source["panel"])) != list(map(str, panel)):
        raise ValueError(f"external-profile panel does not match H1: {path}")
    genes = list(map(str, source["genes"]))
    effects = source["E"]
    if "counts" in source:
        keep = np.asarray(source["counts"]).astype(np.int64) > 0
        genes = [gene for gene, selected in zip(genes, keep) if selected]
        effects = effects[keep]
    grouped: dict[str, list[np.ndarray]] = {}
    for gene, effect in zip(genes, effects):
        grouped.setdefault(gene, []).append(effect)
    return {
        gene: np.mean(rows, axis=0).astype(np.float32) for gene, rows in grouped.items()
    }


def build(force: bool = False) -> dict[str, np.ndarray]:
    """Build or load the deterministic cache consumed by all fitted heads."""

    paths = runtime_paths()
    config = _manifest()
    control = str(config.get("control_label", "non-targeting"))
    profile_path = Path(config["external_profiles"])
    fingerprint_key = hashlib.sha1(
        json.dumps(
            {
                "profiles": [str(profile_path.resolve())],
                "normalization": NORMALIZATION,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:10]
    cache_path = paths.cache / f"training_cache_{fingerprint_key}.npz"
    if cache_path.exists() and not force:
        log(f"loading cache {cache_path}")
        cached = np.load(cache_path, allow_pickle=True)
        return {key: cached[key] for key in cached.files}

    training_path = Path(config["h1_training_cells"])
    adata = sc.read_h5ad(training_path, backed="r")
    panel = np.asarray(adata.var_names).astype(str)
    target_column = str(config.get("target_column", "target_gene"))
    if target_column not in adata.obs:
        target_column = "gene"
    targets = adata.obs[target_column].astype(str).values
    storage = matrix_storage(adata)
    log(f"H1 training matrix storage: {storage}")
    target_sum = _median_total(adata, storage)
    control_indices = np.sort(np.where(targets == control)[0])
    control_mean = _normalized_rows(adata, control_indices, target_sum, storage).mean(
        0
    )

    train_names = np.asarray([name for name in np.unique(targets) if name != control])
    responses = []
    for name in train_names:
        indices = np.sort(np.where(targets == name)[0])
        response = (
            _normalized_rows(adata, indices, target_sum, storage).mean(0)
            - control_mean
        )
        responses.append(response.astype(np.float32))
    del adata
    response = np.vstack(responses)
    log(f"H1 effects {response.shape}; official median target_sum={target_sum:.3f}")

    validation_names = _target_names(config.get("selection_targets"), control)
    test_names = _target_names(config.get("prediction_targets"), control)
    all_genes = np.asarray(
        sorted(set(train_names) | set(validation_names) | set(test_names))
    )
    gene_to_index = {gene: index for index, gene in enumerate(all_genes)}
    train_index = np.asarray([gene_to_index[gene] for gene in train_names])

    embeddings = torch.load(
        config["gene_embeddings"], map_location="cpu", weights_only=False
    )
    embedding_dim = int(next(iter(embeddings.values())).shape[0])
    esm = np.zeros((len(all_genes), embedding_dim), np.float32)
    for index, gene in enumerate(all_genes):
        if gene in embeddings:
            esm[index] = embeddings[gene].float().numpy()

    external_map = _load_external_profiles(panel, profile_path)
    fingerprints = np.zeros((1, len(all_genes), len(panel)), np.float32)
    fingerprint_mask = np.zeros((1, len(all_genes)), np.float32)
    for index, gene in enumerate(all_genes):
        if gene in external_map:
            fingerprints[0, index] = external_map[gene]
            fingerprint_mask[0, index] = 1.0
    log(f"external profile coverage {int(fingerprint_mask.sum())}/{len(all_genes)}")

    result = {
        "panel": panel,
        "all_genes": all_genes,
        "ESM": esm,
        "E": response,
        "eff_gene_idx": train_index.astype(np.int64),
        "FP": fingerprints,
        "fp_mask": fingerprint_mask,
        "fp_names": np.asarray(["external"]),
        "val_genes": np.asarray(validation_names),
        "test_genes": np.asarray(test_names),
        "normalization": np.asarray(NORMALIZATION),
        "normalization_target_sum": np.asarray(target_sum),
    }
    np.savez(cache_path, **result)
    log(f"saved {cache_path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    built = build(force=arguments.force)
    print(
        "H1 effects",
        built["E"].shape,
        "all targets",
        len(built["all_genes"]),
    )
