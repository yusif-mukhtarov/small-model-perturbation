"""Score a fitted run on the raw validation or test counts.

The official evaluator normalizes raw cells to the dataset's median library
size and applies log1p. The same transform is applied here before the predicted
cells are constructed, so every metric is computed in the coordinate system of
cell_eval.

Paper correspondence: Section 5.6, "Construction of predicted expression
vectors", Appendix H, and Section 3, "Task and Evaluation".
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np

from virtualcell.runtime import runtime_paths
from virtualcell.storage import RAW_COUNTS, matrix_storage

DES_B, PDS_B, MAE_B = 0.106, 0.514, 0.027
# Global calibration: mean absolute response over the predicted perturbations.
MEAN_ABSOLUTE_RESPONSE = 0.13


def raw_median_total(adata, chunk_size=2048):
    """Compute the same positive-cell median total used by scanpy/cell_eval."""
    totals = np.empty(adata.n_obs, np.float64)
    for start in range(0, adata.n_obs, chunk_size):
        end = min(start + chunk_size, adata.n_obs)
        block = adata.X[start:end]
        totals[start:end] = (
            np.asarray(block.sum(1)).ravel()
            if hasattr(block, "sum")
            else np.asarray(block).sum(1)
        )
    positive = totals[totals > 0]
    if not len(positive):
        raise ValueError("raw scoring dataset has no cells with positive total counts")
    return float(np.median(positive))


def official_normlog(adata, target_sum):
    """Materialize raw counts and apply official median-total/log1p transform."""
    import scanpy as sc

    if getattr(adata, "isbacked", False):
        adata = adata.to_memory()
    sc.pp.normalize_total(adata, target_sum=float(target_sum))
    sc.pp.log1p(adata)
    adata.uns["official_normalization_target_sum"] = float(target_sum)
    return adata


def scoring_file_identity(path):
    """Fast cache identity that changes with path or file replacement/edit."""
    resolved = os.path.realpath(path)
    stat = os.stat(resolved)
    payload = f"{resolved}\0{stat.st_size}\0{stat.st_mtime_ns}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def load_delta(path, target_mag, dthr):
    artifact = np.load(path, allow_pickle=True)
    genes = artifact["genes"]
    panel = artifact["panel"]
    E = artifact["E"].astype(np.float32)
    raw = np.abs(E).mean()
    sc_ = target_mag / raw if target_mag > 0 else 1.0
    E = E * sc_
    if dthr > 0:
        E[np.abs(E) < dthr] = 0.0
    print(
        f"[score] canonical delta raw|d|={raw:.4f} scale={sc_:.1f} "
        f"-> |d|={np.abs(E).mean():.4f}",
        flush=True,
    )
    return {str(g): E[i] for i, g in enumerate(genes)}, panel


def build_pred(
    areal,
    delta,
    clip_max,
    probability,
    de_count,
    seed=0,
    target_column="target_gene",
    batch_column="batch",
    control_label="non-targeting",
):
    """Canonical matched-control, top-k-graded cell construction.

    Perturbations of ``areal`` without an entry in ``delta`` keep their sampled
    control vectors; their names are listed in
    ``uns["perturbations_without_prediction"]`` of the result.
    """
    rng = np.random.default_rng(seed)
    tg = areal.obs[target_column].astype(str).values
    bt = areal.obs[batch_column].astype(str).values
    X = areal.X
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    X = X.astype(np.float32, copy=False)
    cmask = tg == control_label
    cb = {b: np.where(cmask & (bt == b))[0] for b in np.unique(bt)}
    glob = np.where(cmask)[0]
    src = np.arange(len(tg))
    for i in np.where(~cmask)[0]:
        pool = cb.get(bt[i])
        src[i] = (
            pool[rng.integers(0, len(pool))]
            if pool is not None and len(pool) > 0
            else glob[rng.integers(0, len(glob))]
        )
    pred = X[src].copy()
    pp = np.where(~cmask)[0]
    gs = tg[pp]
    o = np.argsort(gs)
    ps = pp[o]
    gs = gs[o]
    uq, st = np.unique(gs, return_index=True)
    bd = list(st) + [len(gs)]
    without_prediction = []
    for gi, g in enumerate(uq):
        dd = delta.get(g)
        if dd is None:
            without_prediction.append(str(g))
            continue
        dst = ps[bd[gi] : bd[gi + 1]]
        q = probability[g].astype(np.float32)
        k = int(np.clip(np.rint(de_count[g] * 4.0), 1, len(q)))
        rank = np.empty(len(q), np.int32)
        rank[np.argsort(-q, kind="stable")] = np.arange(len(q))
        floor = 1.0 / max(len(dst), 1)
        frac = 1.0 - rank / max(k - 1, 1)
        q = np.where(rank < k, 0.1 + 0.9 * frac, floor)
        respond = rng.random((len(dst), len(dd))) < q[None, :]
        count = respond.sum(0)
        missing = np.flatnonzero(count == 0)
        if len(missing):
            respond[rng.integers(0, len(dst), size=len(missing)), missing] = True
            count[missing] = 1
        pred[dst] += (
            respond.astype(np.float32)
            * (len(dst) / count)[None, :]
            * dd.astype(np.float32)[None, :]
        )
    np.clip(pred, 0.0, clip_max, out=pred)
    if without_prediction:
        print(
            f"[eval] {len(without_prediction)} perturbations of the scored file have "
            "no predicted response and keep their control vectors: "
            + ", ".join(without_prediction),
            flush=True,
        )
    out = ad.AnnData(X=pred, obs=areal.obs.copy(), var=areal.var.copy())
    out.uns["perturbations_without_prediction"] = without_prediction
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=Path, required=True)
    ap.add_argument("--split", choices=("test", "validation"), required=True)
    ap.add_argument(
        "--real-data",
        required=True,
        help="raw-count validation/test H5AD; scoring-only and never read by training",
    )
    ap.add_argument(
        "--response-seed",
        type=int,
        default=0,
        help="seed for the random choice of responding cells and control cells "
        "during construction (build_pred)",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--de-probability", required=True)
    ap.add_argument("--de-count", required=True)
    ap.add_argument("--target-column", default="target_gene")
    ap.add_argument("--batch-column", default="batch")
    ap.add_argument("--control-label", default="non-targeting")
    args = ap.parse_args()
    import shutil
    import time as _time

    from cell_eval import MetricsEvaluator

    print("[eval] stage 1/4: loading and calibrating the predicted responses", flush=True)
    delta, _panel = load_delta(args.delta, MEAN_ABSOLUTE_RESPONSE, 0.0)
    print(f"[eval] stage 2/4: loading real data ({args.split})", flush=True)
    raw_path = os.path.abspath(args.real_data)
    raw_identity = scoring_file_identity(raw_path)
    raw_full = ad.read_h5ad(raw_path, backed="r")
    storage = matrix_storage(raw_full)
    if storage != RAW_COUNTS:
        raise ValueError(
            f"{raw_path} must store raw UMI counts for scoring; found {storage}"
        )
    target_sum = raw_median_total(raw_full)
    print(
        f"[eval] official median library target_sum={target_sum:.3f} from raw {raw_path}",
        flush=True,
    )
    areal = official_normlog(raw_full, target_sum)
    print("[eval] stage 3/4: building predicted cells (control + delta)", flush=True)
    zp = np.load(args.de_probability, allow_pickle=True)
    de_probability = {str(g): zp["probability"][i] for i, g in enumerate(zp["genes"])}
    zc = np.load(args.de_count, allow_pickle=True)
    de_count = {str(g): float(v) for g, v in zip(zc["genes"], zc["predicted_count"])}
    observed_max = (
        areal.X.max() if hasattr(areal.X, "max") else np.asarray(areal.X).max()
    )
    clip_max = float(observed_max) + max(1.0, 10.0 * MEAN_ABSOLUTE_RESPONSE)
    apred = build_pred(
        areal,
        delta,
        clip_max,
        de_probability,
        de_count,
        seed=args.response_seed,
        target_column=args.target_column,
        batch_column=args.batch_column,
        control_label=args.control_label,
    )
    outdir = os.path.abspath(args.out_dir)
    os.makedirs(outdir, exist_ok=True)
    # The differential-expression table of the real cells depends only on the
    # scored file, not on the model. It is computed once per file and reused by
    # every later scoring of that file, which roughly halves the scoring time.
    cache_dir = runtime_paths().cache / "de_real"
    cache_dir.mkdir(parents=True, exist_ok=True)
    de_real_cache = os.path.join(
        str(cache_dir), f"official_median_{target_sum:.3f}_{raw_identity}_{args.split}.csv"
    )
    have_cache = os.path.exists(de_real_cache)
    print(
        "[eval] stage 4/4: cell_eval. Real-data DE table "
        + ("read from" if have_cache else "computed and written to")
        + f" {os.path.basename(de_real_cache)}. DE progress bar below:",
        flush=True,
    )
    _t = _time.time()
    evaluator_threads = int(os.environ.get("VCC_NUM_THREADS", "-1"))
    ev = MetricsEvaluator(
        adata_pred=apred,
        adata_real=areal,
        de_real=(de_real_cache if have_cache else None),
        control_pert=args.control_label,
        pert_col=args.target_column,
        num_threads=evaluator_threads,
        outdir=outdir,
        allow_discrete=False,
        pdex_kwargs={},
    )
    from cell_eval._types import MetricType
    from cell_eval.metrics import metrics_registry

    keep = {
        "overlap_at_N",
        "discrimination_score_l1",
        "mae",
        "de_spearman_sig",
        "de_spearman_lfc_sig",
        "pr_auc",
        "pearson_delta",
    }
    registered = set(metrics_registry.list_metrics(MetricType.DE)) | set(
        metrics_registry.list_metrics(MetricType.ANNDATA_PAIR)
    )
    _, agg = ev.compute(profile="full", skip_metrics=sorted(registered - keep))
    if not have_cache and os.path.exists(os.path.join(outdir, "real_de.csv")):
        shutil.copy(os.path.join(outdir, "real_de.csv"), de_real_cache)
        print(f"[eval] cached the real-data DE table at {de_real_cache}", flush=True)
    print(f"[eval] cell_eval finished in {_time.time() - _t:.0f}s", flush=True)
    a = agg.to_pandas()
    m = a[a["statistic"] == "mean"].iloc[0]
    ov, pds, mae = (
        float(m["overlap_at_N"]),
        float(m["discrimination_score_l1"]),
        float(m["mae"]),
    )
    des_n = max(0, (ov - DES_B) / (1 - DES_B))
    pds_n = max(0, (pds - PDS_B) / (1 - PDS_B))
    mae_n = max(0, 1 - mae / MAE_B)
    vcc = (des_n + pds_n + mae_n) / 3
    summary = {
        "split": args.split,
        "model": "canonical",
        "response_seed": args.response_seed,
        "mean_absolute_response": MEAN_ABSOLUTE_RESPONSE,
        "overlap_at_N": ov,
        "discrimination_score_l1": pds,
        "mae": mae,
        "des_n": des_n,
        "pds_n": pds_n,
        "mae_n": mae_n,
        "vcc": vcc,
        "n_cells": int(areal.n_obs),
        "n_perts": int(areal.obs[args.target_column].nunique()),
        "perturbations_without_prediction": apred.uns["perturbations_without_prediction"],
        "normalization": "official_median_total_log1p",
        "normalization_target_sum": target_sum,
        "raw_scoring_path": raw_path,
        "raw_scoring_identity": raw_identity,
    }
    summary.update(
        de_spearman_sig=float(m["de_spearman_sig"]),
        de_spearman_lfc_sig=float(m["de_spearman_lfc_sig"]),
        pr_auc=float(m["pr_auc"]),
        pearson_delta=float(m["pearson_delta"]),
        response_mode="topk_graded",
        de_probability=args.de_probability,
        de_count=args.de_count,
        response_count_scale=4.0,
        response_topk_min=0.1,
        baseline_mode="matched",
    )
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n##### {args.split.upper()} RESULT: DES(overlap)={ov:.4f} PDS={pds:.4f} MAE={mae:.4f} "
        f"| des_n={des_n:.3f} pds_n={pds_n:.3f} mae_n={mae_n:.3f} | VCC={vcc:.4f} #####",
        flush=True,
    )
    print(
        f"##### GENERALIST: CountSpearman={m['de_spearman_sig']:.4f} "
        f"logFCSpearman={m['de_spearman_lfc_sig']:.4f} AUPRC={m['pr_auc']:.4f} "
        f"Pearson={m['pearson_delta']:.4f} #####",
        flush=True,
    )


if __name__ == "__main__":
    main()
