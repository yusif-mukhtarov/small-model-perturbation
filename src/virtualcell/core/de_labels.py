"""Cache official pdex labels for the *training-only* H1 perturbations.

DES is defined from per-cell MWU/FDR calls, so pseudobulk deltas cannot supply
the supervision.  This runs the exact installed pdex implementation once and
stores both an auditable parquet table and a compact perturbation x gene mask.

Paper correspondence: Section 5.5, "Differential-expression heads" (the
training labels), and Appendix F.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scanpy as sc
import scipy.sparse as sp
from pdex import pdex

from virtualcell.runtime import runtime_paths
from virtualcell.storage import LOG1P_COUNTS, matrix_storage


def official_normlog(path: Path):
    """Load raw or log1p H1 counts and apply the official median-total/log1p."""
    adata = sc.read_h5ad(path)
    storage = matrix_storage(adata)
    print(f"H1 training matrix storage: {storage}", flush=True)
    if sp.issparse(adata.X):
        counts = adata.X.tocsr().astype(np.float32, copy=True)
        if storage == LOG1P_COUNTS:
            counts.data = np.expm1(counts.data)
        totals = np.asarray(counts.sum(1)).ravel().astype(np.float64)
    else:
        counts = np.asarray(adata.X, dtype=np.float32)
        if storage == LOG1P_COUNTS:
            counts = np.expm1(counts)
        totals = counts.sum(1, dtype=np.float64)
    positive = totals[totals > 0]
    if not len(positive):
        raise ValueError("H1 source has no positive library totals")
    target_sum = float(np.median(positive))
    adata.X = counts
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    adata.uns["official_normalization_target_sum"] = target_sum
    return adata, target_sum


def manifest():
    return json.loads(runtime_paths().manifest.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cache = runtime_paths().cache
    cache.mkdir(exist_ok=True)
    parquet = cache / "h1_train_pdex.parquet"
    compact = cache / "h1_train_de_labels.npz"
    if compact.exists() and not args.force:
        z = np.load(compact, allow_pickle=True)
        print(
            f"cache hit {compact}: {len(z['targets'])} perturbations, "
            f"median significant={np.median(z['n_sig']):.0f}"
        )
        return

    cfg = manifest()
    train = Path(cfg["h1_training_cells"])
    target_column = str(cfg.get("target_column", "target_gene"))
    control_label = str(cfg.get("control_label", "non-targeting"))
    adata, target_sum = official_normlog(train)
    print(
        f"pdex on official-normalized training H1 only: {adata.n_obs} cells x {adata.n_vars} genes; "
        f"median target_sum={target_sum:.3f}"
    )
    de = pdex(
        adata,
        groupby=target_column,
        reference=control_label,
        threads=args.threads,
        is_log1p=True,
    )
    de.write_parquet(parquet)

    targets = sorted(set(de["target"].cast(str).to_list()))
    panel = np.asarray(adata.var_names).astype(str)
    t2i = {g: i for i, g in enumerate(targets)}
    g2i = {g: i for i, g in enumerate(panel)}
    sig = np.zeros((len(targets), len(panel)), dtype=bool)
    abs_lfc = np.zeros((len(targets), len(panel)), dtype=np.float16)
    for target, feature, fdr, lfc in de.select(
        "target", "feature", "fdr", "log2_fold_change"
    ).iter_rows():
        i, j = t2i[str(target)], g2i[str(feature)]
        sig[i, j] = bool(fdr < 0.05)
        abs_lfc[i, j] = np.float16(abs(lfc))
    n_sig = sig.sum(1).astype(np.int32)
    np.savez_compressed(
        compact,
        targets=np.asarray(targets),
        panel=panel,
        significant=sig,
        abs_log2fc=abs_lfc,
        n_sig=n_sig,
        normalization=np.array("official_median_total_log1p"),
        normalization_target_sum=np.array(target_sum),
    )
    print(
        f"saved {compact} and {parquet}; significant genes "
        f"min/median/max={n_sig.min()}/{np.median(n_sig):.0f}/{n_sig.max()}"
    )


if __name__ == "__main__":
    main()
