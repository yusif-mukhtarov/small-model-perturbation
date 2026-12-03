"""Build the external profile rows from the declared source datasets.

The output is written into the run directory; nothing from an earlier run is
read.

Paper correspondence: Section 5.2, "Source profiles", and Appendix B.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from virtualcell.storage import LOG1P_COUNTS, RAW_COUNTS, matrix_storage

CTRL = {"control", "non-targeting", "non_targeting", "nt", "ctrl"}


def require_storage(adata, expected: str, path: Path) -> None:
    """Check that a source has the expected storage."""

    found = matrix_storage(adata)
    if found != expected:
        raise ValueError(f"{path} must store {expected}; found {found}")


def is_ctrl(value: str) -> bool:
    value = str(value).strip().lower()
    return value in CTRL or value.startswith("non-target")


def strip_guide(value: str) -> str:
    value = str(value)
    match = re.match(r"^(.*?)(g\d+)$", value)
    return match.group(1) if match else value


def median_total(adata, already_log: bool, chunk_size: int = 2048) -> float:
    # Public Replogle count files store the exact matrix row sums in ``ncounts``.
    # Verify representative rows before using it; this avoids a redundant 65 GB
    # pass over the genome-wide matrix without trusting unvalidated metadata.
    if not already_log and "ncounts" in adata.obs:
        probe = np.unique(
            np.linspace(0, adata.n_obs - 1, min(64, adata.n_obs), dtype=np.int64)
        )
        block = adata.X[probe]
        observed = (
            np.asarray(block.sum(1)).ravel()
            if hasattr(block, "sum")
            else np.asarray(block).sum(1)
        )
        declared = pd.to_numeric(
            adata.obs.iloc[probe]["ncounts"], errors="coerce"
        ).to_numpy(np.float64)
        if np.allclose(observed, declared, rtol=0.0, atol=1e-5):
            positive = pd.to_numeric(adata.obs["ncounts"], errors="coerce").to_numpy(
                np.float64
            )
            positive = positive[np.isfinite(positive) & (positive > 0)]
            if len(positive):
                return float(np.median(positive))
    totals = np.empty(adata.n_obs, np.float64)
    for start in range(0, adata.n_obs, chunk_size):
        end = min(start + chunk_size, adata.n_obs)
        block = adata.X[start:end]
        if sp.issparse(block):
            block = block.tocsr().astype(np.float64, copy=True)
            if already_log:
                block.data = np.expm1(block.data)
            totals[start:end] = np.asarray(block.sum(1)).ravel()
        else:
            block = np.asarray(block)
            if already_log:
                block = np.expm1(block.astype(np.float64))
            totals[start:end] = block.sum(1, dtype=np.float64)
    positive = totals[totals > 0]
    if not len(positive):
        raise ValueError("dataset has no positive library totals")
    return float(np.median(positive))


def count_norm(
    x: np.ndarray, target_sum: float, totals: np.ndarray | None = None
) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    total = x.sum(1, keepdims=True) if totals is None else totals.reshape(-1, 1)
    total[total == 0] = 1
    return np.log1p(x * (target_sum / total)).astype(np.float32)


def log_norm(x: np.ndarray, target_sum: float) -> np.ndarray:
    counts = np.expm1(x.astype(np.float64, copy=False))
    total = counts.sum(1, keepdims=True)
    total[total == 0] = 1
    return np.log1p(counts * (target_sum / total)).astype(np.float32)


def panel_from_h1(path: Path) -> tuple[np.ndarray, dict[str, int]]:
    x = sc.read_h5ad(path, backed="r")
    panel = np.asarray(x.var_names).astype(str)
    del x
    return panel, {name: i for i, name in enumerate(panel)}


def local_effects(paths: list[Path], panel: np.ndarray, pidx: dict[str, int]):
    rows, genes, contexts, counts = [], [], [], []
    for path in paths:
        print("[profiles] local", path, flush=True)
        a = sc.read_h5ad(path, backed="r")
        require_storage(a, LOG1P_COUNTS, path)
        target_sum = median_total(a, already_log=True)
        print(f"[profiles] official median target_sum={target_sum:.3f}", flush=True)
        columns = np.asarray([pidx.get(str(x), -1) for x in a.var_names])
        raw = (
            a.obs["target_gene"].astype(str).values
            if "target_gene" in a.obs
            else a.obs["guide"].astype(str).values
        )
        target = np.asarray([strip_guide(x) for x in raw])
        # Jiang guides are named GENEg1, GENEg2, ...; the non-targeting guides
        # NTg1 to NTg14 reduce to "NT", which is_ctrl accepts. Cells without a
        # target name read as "nan".
        control = np.asarray([is_ctrl(x) or x == "nan" for x in target])
        names = ["__control__"] + sorted(set(target[~control]))
        name_to_i = {name: i for i, name in enumerate(names)}
        group = np.asarray(
            [0 if flag else name_to_i[name] for name, flag in zip(target, control)],
            np.int64,
        )
        sums = np.zeros((len(names), a.n_vars), np.float64)
        group_counts = np.zeros(len(names), np.int64)
        for start in range(0, a.n_obs, 2048):
            end = min(start + 2048, a.n_obs)
            block = a.X[start:end]
            if sp.issparse(block):
                block = block.tocsr().astype(np.float64, copy=True)
                block.data = np.expm1(block.data)
                total = np.asarray(block.sum(1)).ravel()
                total[total == 0] = 1
                block = sp.diags(target_sum / total) @ block
                block.data = np.log1p(block.data)
                block = block.toarray()
            else:
                block = log_norm(np.asarray(block), target_sum).astype(
                    np.float64, copy=False
                )
            local_group = group[start:end]
            for group_i in np.unique(local_group):
                mask = local_group == group_i
                sums[group_i] += block[mask].sum(0)
                group_counts[group_i] += mask.sum()
        base = sums[0] / max(group_counts[0], 1)
        for gene in names[1:]:
            i = name_to_i[gene]
            if group_counts[i] < 5:
                continue
            effect = sums[i] / group_counts[i] - base
            out = np.zeros(len(panel), np.float32)
            keep = columns >= 0
            out[columns[keep]] = effect[keep]
            rows.append(out)
            genes.append(gene)
            contexts.append(path.stem)
            counts.append(group_counts[i])
        del a
    return rows, genes, contexts, counts


def countspace_effects(paths: list[Path], panel: np.ndarray, pidx: dict[str, int]):
    rows, genes, contexts, counts_out = [], [], [], []
    for path in paths:
        print("[profiles] countspace", path, flush=True)
        a = sc.read_h5ad(path, backed="r")
        require_storage(a, RAW_COUNTS, path)
        target_sum = median_total(a, already_log=False)
        print(f"[profiles] official median target_sum={target_sum:.3f}", flush=True)
        mapped = np.asarray([pidx.get(str(x), -1) for x in a.var_names])
        keep_cols = np.flatnonzero(mapped >= 0)
        panel_cols = mapped[keep_cols]
        target = a.obs["perturbation"].astype(str).values
        names = ["__control__"] + sorted({x for x in target if not is_ctrl(x)})
        name_to_i = {x: i for i, x in enumerate(names)}
        row_group = np.asarray(
            [0 if is_ctrl(x) else name_to_i.get(x, -1) for x in target]
        )
        sums = np.zeros((len(names), len(keep_cols)), np.float64)
        counts = np.zeros(len(names), np.int64)
        for start in range(0, a.n_obs, 8192):
            end = min(start + 8192, a.n_obs)
            group = row_group[start:end]
            valid = group >= 0
            if not valid.any():
                continue
            x = a.X[start:end, :]
            x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
            total = x.sum(1, dtype=np.float64)
            x = count_norm(x[:, keep_cols], target_sum, total)
            for group_i in np.unique(group[valid]):
                mask = group == group_i
                sums[group_i] += x[mask].sum(0)
                counts[group_i] += mask.sum()
        base = sums[0] / max(counts[0], 1)
        for gene in names[1:]:
            i = name_to_i[gene]
            if counts[i] < 10:
                continue
            out = np.zeros(len(panel), np.float32)
            out[panel_cols] = sums[i] / counts[i] - base
            rows.append(out)
            genes.append(gene)
            contexts.append(path.stem)
            counts_out.append(counts[i])
        del a
    return rows, genes, contexts, counts_out


def write(path: Path, panel, genes, rows, contexts, counts):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        panel=np.asarray(panel),
        genes=np.asarray(genes),
        E=np.vstack(rows).astype(np.float32),
        ctx=np.asarray(contexts),
        counts=np.asarray(counts, dtype=np.int64),
    )
    print(f"[profiles] wrote {path}: {len(genes)} rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    cfg = json.loads(args.manifest.read_text())
    raw = cfg["raw_profile_rows"]
    panel, pidx = panel_from_h1(Path(cfg["h1_training_cells"]))
    out = args.out_dir
    # Row order: the three cytokine Jiang sources, the Replogle sources, then
    # the insulin and TGF-beta Jiang sources. The rows of one perturbation are
    # averaged later, and the order affects that mean at floating-point precision.
    local = [Path(x) for x in raw["external_local_h5ads"]]
    replogle = [Path(x) for x in raw["external_count_h5ads"]]
    r1 = local_effects(local[:3], panel, pidx)
    r2 = countspace_effects(replogle, panel, pidx)
    r3 = local_effects(local[3:], panel, pidx)
    ext_genes = r1[1] + r2[1] + r3[1]
    ext_rows = r1[0] + r2[0] + r3[0]
    ext_ctx = r1[2] + r2[2] + r3[2]
    ext_counts = r1[3] + r2[3] + r3[3]
    write(out / "external.npz", panel, ext_genes, ext_rows, ext_ctx, ext_counts)


if __name__ == "__main__":
    main()
