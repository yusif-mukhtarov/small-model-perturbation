"""Response-predictor variants evaluated under one shared pipeline.

Every variant reads the same run-local cache as the canonical model (external
and KOLF profiles, H1 training responses, ESM2 vectors) and writes a delta
artifact in the canonical format. Scoring then applies the identical global
calibration (mean absolute response 0.13), DE heads and cell construction, so
only the response predictor differs between rows.

Usage (inside a fitted run, with VIRTUALCELL_RUN_DIR / manifest env set):
    python variants.py NAME [NAME ...]
"""

import sys

import numpy as np
import torch

from virtualcell.core import training_data
from virtualcell.core.direct_neural import (
    align_kolf,
    cross_multiview_kernel,
    hierarchical_readout_regression,
    neural_features,
    row_pca_basis,
    self_zero,
    train_neural_ensemble,
    unit_mean_abs,
)
from virtualcell.core.transfer_utils import centered_kernel_ridge, normalize_rows
from virtualcell.runtime import runtime_paths

EPS = 1e-8


def load():
    paths = runtime_paths()
    data = training_data.build()
    train_index = data["eff_gene_idx"]
    all_genes = data["all_genes"].astype(str)
    train_names = all_genes[train_index]
    query_names = np.concatenate((data["val_genes"], data["test_genes"])).astype(str)
    lookup = {g: i for i, g in enumerate(all_genes)}
    query_index = np.asarray([lookup[g] for g in query_names])
    panel = data["panel"].astype(str)
    kolf = paths.cache / "kolf_rows.npz"
    return dict(
        paths=paths,
        data=data,
        panel=panel,
        train_names=train_names,
        query_names=query_names,
        train_index=train_index,
        query_index=query_index,
        response=data["E"].astype(np.float64),
        train_views=[
            data["FP"][0, train_index].astype(np.float64),
            align_kolf(train_names, panel, kolf),
        ],
        query_views=[
            data["FP"][0, query_index].astype(np.float64),
            align_kolf(query_names, panel, kolf),
        ],
    )


def components(s, seeds=(42, 43, 44)):
    """Recompute every branch of the canonical model (identical constants)."""
    tv, qv, y = s["train_views"], s["query_views"], s["response"]
    kt, kq = cross_multiview_kernel(
        tv, qv, s["train_names"], s["query_names"], s["panel"], (1.0, 4.0),
        normalization_total=6.0, zero_target_coordinate=True,
    )
    core = unit_mean_abs(centered_kernel_ridge(kt, kq, y, 0.3))
    hier_raw = hierarchical_readout_regression(tv, qv, y)
    hier = unit_mean_abs(hier_raw)
    log_amp = np.log(np.maximum(np.abs(y).mean(1), EPS))
    tr = normalize_rows(np.concatenate([normalize_rows(v) for v in tv], 1))
    qr = normalize_rows(np.concatenate([normalize_rows(v) for v in qv], 1))
    pred = centered_kernel_ridge(tr @ tr.T, qr @ tr.T, log_amp[:, None], 1.0).reshape(-1)
    lo, hi = np.quantile(log_amp, [0.05, 0.95])
    amplitude = np.exp(np.clip(pred, lo, hi))
    mean, basis = row_pca_basis(y, 32)
    xn, qn = neural_features(tv, qv, s["data"]["ESM"][s["train_index"]],
                             s["data"]["ESM"][s["query_index"]], basis)
    latent = ((y - mean) @ basis.T).astype(np.float32)
    neural = train_neural_ensemble(xn, qn, latent, mean, basis, list(seeds),
                                   torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return dict(core=core, hier=hier, hier_raw=hier_raw, amplitude=amplitude,
                neural=unit_mean_abs(neural), tr=tr, qr=qr)


def similarity_aggregation(s, temps=(0.01, 0.02, 0.05, 0.1, 0.2, 0.5)):
    """TransPert-style baseline: similarity-weighted average of H1 responses.

    Similarity is the cosine of the self-zeroed, concatenated external+KOLF
    profiles; the softmax temperature is chosen by five-fold out-of-fold
    Pearson on the H1 training perturbations only.
    """
    def rep(views, names):
        z = [normalize_rows(self_zero(v, names, s["panel"])) for v in views]
        return normalize_rows(np.concatenate(z, 1))

    tr = rep(s["train_views"], s["train_names"])
    qr = rep(s["query_views"], s["query_names"])
    y = s["response"]

    def agg(sim, yy, t):
        logits = sim / t
        logits -= logits.max(1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(1, keepdims=True)
        return w @ yy

    folds = np.array_split(np.random.default_rng(11).permutation(len(y)), 5)
    best, best_t = -np.inf, None
    for t in temps:
        scores = []
        for va in folds:
            trn = np.setdiff1d(np.arange(len(y)), va)
            p = agg(tr[va] @ tr[trn].T, y[trn], t)
            pc = p - p.mean(1, keepdims=True)
            yc = y[va] - y[va].mean(1, keepdims=True)
            scores.append(np.mean((pc * yc).sum(1) / np.maximum(
                np.linalg.norm(pc, axis=1) * np.linalg.norm(yc, axis=1), 1e-12)))
        if np.mean(scores) > best:
            best, best_t = float(np.mean(scores)), t
    print(f"[transpert_style] temperature {best_t} (OOF Pearson {best:.4f})", flush=True)
    return agg(qr @ tr.T, y, best_t)


def linear_ahlmann_eltze(s, k=10, lam=0.1):
    """Linear baseline of Ahlmann-Eltze et al. (2025) for unseen perturbations.

    Gene embeddings G are the top-k principal directions of the training
    responses; a perturbation is embedded by its target gene's row of G.
    """
    y = s["response"].T  # genes x perturbations
    b = y.mean(1, keepdims=True)
    u, _, _ = np.linalg.svd(y - b, full_matrices=False)
    G = u[:, :k]
    pos = {g: i for i, g in enumerate(s["panel"])}

    def emb(names):
        return np.stack([G[pos[n]] if n in pos else np.zeros(k) for n in names])

    P = emb(s["train_names"])
    left = np.linalg.solve(G.T @ G + lam * np.eye(k), G.T @ (y - b))
    W = left @ P @ np.linalg.inv(P.T @ P + lam * np.eye(k))
    return (b + G @ W @ emb(s["query_names"]).T).T


def save(s, name, effect):
    out = s["paths"].artifacts / f"delta_{name}.npz"
    if out.exists():  # outputs are deterministic, so an existing artifact is kept
        print(f"exists {out}", flush=True)
        return
    np.savez_compressed(out, genes=s["query_names"], panel=s["panel"],
                        E=np.asarray(effect, np.float32))
    print(f"saved {out} mean|E|={np.abs(effect).mean():.5f}", flush=True)


def main(names):
    s = load()
    c, fitted_seeds = None, None
    for name in names:
        if name in {"no_neural", "no_krr", "no_hr", "no_mag", "canonical_recomputed"} or name.startswith("seeds_"):
            seeds = tuple(int(x) for x in name.split("_")[1:]) if name.startswith("seeds_") else (42, 43, 44)
            if c is None or seeds != fitted_seeds:
                c = components(s, seeds)
                fitted_seeds = seeds
            direct = unit_mean_abs(0.70 * c["core"] + 0.30 * c["hier"])
            full = unit_mean_abs(0.70 * direct + 0.30 * c["neural"])
            effect = {
                "canonical_recomputed": full * c["amplitude"][:, None],
                "no_neural": direct * c["amplitude"][:, None],
                "no_krr": unit_mean_abs(0.70 * c["hier"] + 0.30 * c["neural"]) * c["amplitude"][:, None],
                "no_hr": unit_mean_abs(0.70 * c["core"] + 0.30 * c["neural"]) * c["amplitude"][:, None],
                "no_mag": full,
            }.get(name, full * c["amplitude"][:, None])
        elif name == "b_mean":
            effect = np.repeat(s["response"].mean(0, keepdims=True), len(s["query_names"]), 0)
        elif name == "b_external":
            effect = s["query_views"][0]
        elif name == "b_kolf":
            effect = s["query_views"][1]
        elif name == "b_ridge":
            effect = hierarchical_readout_regression(s["train_views"], s["query_views"], s["response"])
        elif name == "b_transpert_style":
            effect = similarity_aggregation(s)
        elif name == "b_linear":
            effect = linear_ahlmann_eltze(s)
        else:
            raise SystemExit(f"unknown variant {name}")
        save(s, name, effect)


if __name__ == "__main__":
    main(sys.argv[1:])
