"""Train the canonical external+KOLF direct/neural response model.

All supervised targets are measured H1 *training* effects.  Validation/test
expression is never read. Held-out perturbation identities are used only to retrieve the
legal source profiles and gene embeddings required to make predictions.

Paper correspondence: Section 5.3, "Response direction" (direct and neural
models), Section 5.4, "Magnitude and calibration", and Appendices C to E.
"""

from __future__ import annotations

import json
import math
import random

import numpy as np
import torch
from torch import nn

from virtualcell.core import training_data
from virtualcell.core.transfer_utils import (
    align_kolf,
    centered_kernel_ridge,
    normalize_rows,
)
from virtualcell.runtime import runtime_paths

EPS = 1e-8


def self_zero(values: np.ndarray, names: np.ndarray, panel: np.ndarray) -> np.ndarray:
    out = values.copy()
    position = {str(gene): index for index, gene in enumerate(panel.astype(str))}
    for row, name in enumerate(names.astype(str)):
        column = position.get(str(name))
        if column is not None:
            out[row, column] = 0.0
    return out


def cross_multiview_kernel(
    train_views: list[np.ndarray],
    query_views: list[np.ndarray],
    train_names: np.ndarray,
    query_names: np.ndarray,
    panel: np.ndarray,
    weights: tuple[float, ...],
    normalization_total: float | None = None,
    zero_target_coordinate: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    train_kernel = np.zeros((len(train_names), len(train_names)), np.float64)
    query_kernel = np.zeros((len(query_names), len(train_names)), np.float64)
    total = 0.0
    for train, query, weight in zip(train_views, query_views, weights):
        if weight <= 0:
            continue
        if zero_target_coordinate:
            train = self_zero(train, train_names, panel)
            query = self_zero(query, query_names, panel)
        train_n = normalize_rows(train)
        query_n = normalize_rows(query)
        train_kernel += weight * (train_n @ train_n.T)
        query_kernel += weight * (query_n @ train_n.T)
        total += weight
    divisor = total if normalization_total is None else float(normalization_total)
    if divisor <= 0 or divisor < total:
        raise ValueError(
            "normalization_total must be positive and at least the active weight sum"
        )
    return train_kernel / divisor, query_kernel / divisor


def agreement_groups(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(0, keepdims=True)
    correlations = []
    for a in range(x.shape[1]):
        for b in range(a + 1, x.shape[1]):
            value = np.sum(centered[:, a] * centered[:, b], axis=0)
            value /= np.maximum(
                np.linalg.norm(centered[:, a], axis=0)
                * np.linalg.norm(centered[:, b], axis=0),
                1e-12,
            )
            correlations.append(value)
    agreement = np.mean(correlations, axis=0)
    variance = np.mean(np.square(centered), axis=0)
    ratio = np.log((variance.max(0) + 1e-12) / (variance.mean(0) + 1e-12))
    return np.digitize(
        agreement, np.quantile(agreement, [0.25, 0.5, 0.75])
    ) * 2 + np.digitize(ratio, np.quantile(ratio, [0.5]))


def hierarchical_readout_regression(
    train_views: list[np.ndarray],
    query_views: list[np.ndarray],
    response: np.ndarray,
    ridge: float = 0.001,
    pool: float = 0.3,
) -> np.ndarray:
    x = np.stack(train_views, axis=1).astype(np.float64)
    q = np.stack(query_views, axis=1).astype(np.float64)
    xtx = np.einsum("nsg,ntg->gst", x, x)
    xty = np.einsum("nsg,ng->gs", x, response)
    scale = np.maximum(np.trace(xtx, axis1=1, axis2=2) / x.shape[1], 1e-10)
    groups = agreement_groups(x)
    prior = np.zeros_like(xty)
    for group in np.unique(groups):
        use = groups == group
        prior[use] = np.linalg.solve(
            xtx[use].sum(0) + 1e-8 * np.eye(x.shape[1]), xty[use].sum(0)
        )
    matrix = (
        xtx + ((ridge + pool) * scale + 1e-8)[:, None, None] * np.eye(x.shape[1])[None]
    )
    rhs = xty + (pool * scale)[:, None] * prior
    beta = np.linalg.solve(matrix, rhs[..., None])[..., 0].T
    return np.einsum("nsg,sg->ng", q, beta)


def row_pca_basis(y: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    mean = y.mean(0, keepdims=True)
    centered = y - mean
    values, vectors = np.linalg.eigh(centered @ centered.T)
    order = np.argsort(values)[::-1]
    values, vectors = np.maximum(values[order], 0), vectors[:, order]
    keep = values > max(float(values[0]) * 1e-10, 1e-12)
    values, vectors = values[keep], vectors[:, keep]
    rank = min(rank, len(values))
    basis = (vectors[:, :rank].T @ centered) / np.sqrt(values[:rank, None])
    return mean.reshape(-1).astype(np.float32), basis.astype(np.float32)


def pca_fit_apply(
    train: np.ndarray, query: np.ndarray, rank: int
) -> tuple[np.ndarray, np.ndarray]:
    mean, basis = row_pca_basis(train.astype(np.float64), rank)
    return (train - mean) @ basis.T, (query - mean) @ basis.T


def neural_profile_summaries(x: np.ndarray) -> np.ndarray:
    absolute = np.abs(x)
    return np.column_stack(
        [
            x.mean(1),
            x.std(1),
            absolute.mean(1),
            np.sqrt(np.square(x).mean(1)),
            np.quantile(absolute, (0.5, 0.9, 0.99), axis=1).T,
            (x > 0).mean(1),
            (x < 0).mean(1),
        ]
    ).astype(np.float32)


def fixed_sketch(x: np.ndarray, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    projection = rng.choice(
        np.asarray([-1.0, 1.0], np.float32), size=(x.shape[1], dim)
    ) / math.sqrt(dim)
    return (x @ projection).astype(np.float32)


def neural_features(
    train_views: list[np.ndarray],
    query_views: list[np.ndarray],
    train_esm: np.ndarray,
    query_esm: np.ndarray,
    response_basis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train_parts, query_parts = [], []
    for source, (train, query) in enumerate(zip(train_views, query_views)):
        train_n, query_n = normalize_rows(train), normalize_rows(query)
        train_parts.extend(
            [
                train_n @ response_basis.T,
                neural_profile_summaries(train),
                fixed_sketch(train_n, 24, 7100 + source),
            ]
        )
        query_parts.extend(
            [
                query_n @ response_basis.T,
                neural_profile_summaries(query),
                fixed_sketch(query_n, 24, 7100 + source),
            ]
        )
    esm_train, esm_query = pca_fit_apply(train_esm, query_esm, 32)
    train_parts.append(esm_train)
    query_parts.append(esm_query)
    x, q = np.concatenate(train_parts, 1), np.concatenate(query_parts, 1)
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-6] = 1.0
    return ((x - mean) / std).astype(np.float32), ((q - mean) / std).astype(np.float32)


class CompactRegressor(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


def train_neural_ensemble(
    x: np.ndarray,
    q: np.ndarray,
    target: np.ndarray,
    response_mean: np.ndarray,
    response_basis: np.ndarray,
    seeds: list[int],
    device: torch.device,
) -> np.ndarray:
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    yt = torch.as_tensor(target, dtype=torch.float32, device=device)
    mean_t = torch.as_tensor(response_mean, dtype=torch.float32, device=device)
    basis_t = torch.as_tensor(response_basis, dtype=torch.float32, device=device)
    outputs = []
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = CompactRegressor(x.shape[1], target.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
        for _ in range(400):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            predicted = model(xt)
            mse = torch.mean((predicted - yt) ** 2)
            decoded_pred = mean_t + predicted @ basis_t
            decoded_true = mean_t + yt @ basis_t
            cosine = torch.nn.functional.cosine_similarity(
                decoded_pred, decoded_true, dim=1, eps=1e-8
            ).mean()
            loss = mse + 0.5 * (1.0 - cosine)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            latent = model(torch.as_tensor(q, dtype=torch.float32, device=device))
            outputs.append((mean_t + latent @ basis_t).cpu().numpy())
    return np.mean(outputs, axis=0)


def unit_mean_abs(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.abs(x).mean(1, keepdims=True), EPS)


def main() -> None:
    paths = runtime_paths()
    data = training_data.build()
    kolf_path = paths.cache / "kolf_rows.npz"
    train_index = data["eff_gene_idx"]
    all_genes = data["all_genes"].astype(str)
    train_names = all_genes[train_index]
    query_names = np.concatenate((data["val_genes"], data["test_genes"])).astype(str)
    lookup = {gene: index for index, gene in enumerate(all_genes)}
    query_index = np.asarray([lookup[gene] for gene in query_names])
    panel = data["panel"].astype(str)
    response = data["E"].astype(np.float64)
    train_views = [
        data["FP"][0, train_index].astype(np.float64),
        align_kolf(train_names, panel, kolf_path),
    ]
    query_views = [
        data["FP"][0, query_index].astype(np.float64),
        align_kolf(query_names, panel, kolf_path),
    ]

    core_weights = (1.0, 4.0)
    core_normalization_total = 6.0
    core_lambda = 0.3
    train_kernel, query_kernel = cross_multiview_kernel(
        train_views,
        query_views,
        train_names,
        query_names,
        panel,
        core_weights,
        normalization_total=core_normalization_total,
        zero_target_coordinate=True,
    )
    kernel_response = centered_kernel_ridge(
        train_kernel, query_kernel, response, core_lambda
    )
    core = unit_mean_abs(kernel_response)
    hierarchical = hierarchical_readout_regression(train_views, query_views, response)
    direct = unit_mean_abs(0.70 * core + 0.30 * unit_mean_abs(hierarchical))

    log_amplitude = np.log(np.maximum(np.abs(response).mean(1), EPS))
    train_representation = normalize_rows(
        np.concatenate([normalize_rows(view) for view in train_views], axis=1)
    )
    query_representation = normalize_rows(
        np.concatenate([normalize_rows(view) for view in query_views], axis=1)
    )
    predicted_log_amplitude = centered_kernel_ridge(
        train_representation @ train_representation.T,
        query_representation @ train_representation.T,
        log_amplitude[:, None],
        1.0,
    ).reshape(-1)
    low, high = np.quantile(log_amplitude, [0.05, 0.95])
    amplitude = np.exp(np.clip(predicted_log_amplitude, low, high))

    response_mean, response_basis = row_pca_basis(response, 32)
    x_neural, q_neural = neural_features(
        train_views,
        query_views,
        data["ESM"][train_index],
        data["ESM"][query_index],
        response_basis,
    )
    latent_target = ((response - response_mean) @ response_basis.T).astype(np.float32)
    neural = train_neural_ensemble(
        x_neural,
        q_neural,
        latent_target,
        response_mean,
        response_basis,
        [42, 43, 44],
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    direction = unit_mean_abs(0.70 * direct + 0.30 * unit_mean_abs(neural))
    effect = direction * amplitude[:, None]

    out = paths.artifacts / "delta_canonical.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        genes=query_names,
        panel=panel,
        E=effect.astype(np.float32),
        direction=direction.astype(np.float32),
        direct_direction=direct.astype(np.float32),
        neural_direction=neural.astype(np.float32),
        predicted_amplitude=amplitude.astype(np.float32),
    )
    report = {
        "artifact": str(out),
        "n_h1_training_perturbations": len(train_names),
        "n_queries": len(query_names),
        "validation_test_expression_loaded": False,
        "artifact_inputs": "current run-local raw-derived cache only",
        "architecture": "external+KOLF multi-view KRR + per-gene ridge; 70/30 neural blend",
        "core_source_weights": list(core_weights),
        "core_kernel_numerator_weights": {"external": 1.0, "KOLF": 4.0},
        "core_kernel_normalization_total": core_normalization_total,
        "feature_sources": ["external", "KOLF"],
        "core_lambda": core_lambda,
        "hierarchical_gene_weight": 0.3,
        "hierarchical_gene": {
            "ridge": 0.001,
            "pool": 0.3,
            "prior": "source_agreement_group",
        },
        "amplitude": {
            "model": "kernel_ridge",
            "alpha": 1.0,
        },
        "neural_weight": 0.3,
        "neural_seeds": [42, 43, 44],
        "neural": {
            "response_rank": 32,
            "hidden": 256,
            "hidden_layers": 3,
            "dropout": 0.1,
            "epochs": 400,
            "cosine_weight": 0.5,
        },
        "mean_abs_before_score_normalization": float(np.abs(effect).mean()),
    }
    report_path = paths.artifacts / "training_canonical.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
