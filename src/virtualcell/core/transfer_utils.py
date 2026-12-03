"""Shared response-transfer math used by the training stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def normalize_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def align_kolf(names: np.ndarray, panel: np.ndarray, path: Path) -> np.ndarray:
    """Return the KOLF rows of ``names`` on ``panel``; zero where none exists."""
    z = np.load(path, allow_pickle=True)
    if not np.array_equal(z["panel"].astype(str), panel.astype(str)):
        raise ValueError("KOLF panel mismatch")
    lookup = {str(gene): index for index, gene in enumerate(z["genes"].astype(str))}
    out = np.zeros((len(names), len(panel)), np.float64)
    mask = (
        z["mask"].astype(bool) if "mask" in z.files else np.ones(len(z["genes"]), bool)
    )
    for row, name in enumerate(names.astype(str)):
        index = lookup.get(str(name))
        if index is not None and mask[index]:
            out[row] = z["E"][index]
    return out


def centered_kernel_ridge(
    k_train: np.ndarray,
    k_val: np.ndarray,
    y_train: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Dual kernel ridge regression with an explicit response intercept."""
    n = len(k_train)
    one = np.ones((n, n), np.float64) / n
    centered_train = k_train - one @ k_train - k_train @ one + one @ k_train @ one
    centered_val = k_val - k_val.mean(1, keepdims=True) - k_train.mean(0, keepdims=True)
    centered_val += k_train.mean()
    response_mean = y_train.mean(0, keepdims=True)
    alpha = np.linalg.solve(centered_train + lam * np.eye(n), y_train - response_mean)
    return response_mean + centered_val @ alpha


def soft_neighbors(sim: np.ndarray, y: np.ndarray, k: int, temp: float) -> np.ndarray:
    k = min(k, sim.shape[1])
    index = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    logits = np.take_along_axis(sim, index, axis=1) / temp
    logits -= logits.max(1, keepdims=True)
    weight = np.exp(logits)
    weight /= weight.sum(1, keepdims=True)
    return np.einsum("pk,pkg->pg", weight, y[index])
