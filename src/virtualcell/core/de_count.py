"""Train a perturbation-level H1 significant-gene count predictor.

The response head predicts DE propensity per readout.  This model turns the
18,080 propensities and legal external fingerprints into one target-specific
count K.  Training labels are exact pdex FDR<0.05 counts from H1 training only;
cross-validation always holds out complete perturbations.

Paper correspondence: Section 5.5, "Differential-expression heads", and
Appendix G.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor

from virtualcell.core import training_data
from virtualcell.runtime import runtime_paths


def robust_summaries(x: np.ndarray) -> np.ndarray:
    """Fixed-dimensional distribution summaries for [perturbation, readout]."""
    q = np.quantile(
        x, [0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1], axis=1
    ).T
    return np.c_[
        x.mean(1),
        x.std(1),
        np.abs(x).mean(1),
        np.sqrt(np.square(x).mean(1)),
        q,
        (np.abs(x) > 0.01).mean(1),
        (np.abs(x) > 0.05).mean(1),
        (np.abs(x) > 0.10).mean(1),
    ].astype(np.float32)


def prevalence_adjustment(p: np.ndarray, prevalence: float) -> np.ndarray:
    """Apply the fixed prevalence-odds transform used by the count head."""
    weight = (1.0 - prevalence) / prevalence
    return p / np.maximum(weight - (weight - 1.0) * p, 1e-8)


def make_count_features(
    probability: np.ndarray,
    external: np.ndarray,
    kolf: np.ndarray,
    availability: np.ndarray,
    prevalence: float,
) -> np.ndarray:
    adjusted_probability = prevalence_adjustment(probability, prevalence)
    return np.c_[
        robust_summaries(probability),
        robust_summaries(adjusted_probability),
        robust_summaries(external),
        robust_summaries(kolf),
        robust_summaries(external + kolf),
        availability,
    ].astype(np.float32)


def new_model(seed: int = 1) -> ExtraTreesRegressor:
    # Large leaves are deliberate: only 150 H1 perturbations supervise this head.
    return ExtraTreesRegressor(
        n_estimators=750,
        min_samples_leaf=8,
        max_features=0.7,
        random_state=seed,
        n_jobs=-1,
    )


def main() -> None:
    paths = runtime_paths()
    z = training_data.build()
    cv = np.load(
        paths.artifacts / "de_probability_kolf_kernel_cv.npz", allow_pickle=True
    )
    names = cv["targets"].astype(str)
    probability = cv["probability"].astype(np.float32)
    label = cv["label"].astype(np.float32)
    prevalence = float(label.mean())

    all_names = z["all_genes"].astype(str)
    name_to_idx = {g: i for i, g in enumerate(all_names)}
    idx = np.asarray([name_to_idx[g] for g in names])
    external = z["FP"][0, idx].astype(np.float32)
    kz = np.load(paths.cache / "kolf_rows.npz", allow_pickle=True)
    lookup = {str(g): i for i, g in enumerate(kz["genes"].astype(str))}
    kolf = np.zeros_like(external)
    for row, gene in enumerate(names):
        source_row = lookup.get(str(gene))
        if source_row is not None and bool(kz["mask"][source_row]):
            kolf[row] = kz["E"][source_row]
    availability = np.column_stack(
        [z["fp_mask"][0, idx], np.any(np.abs(kolf) > 0, axis=1)]
    ).astype(np.float32)
    x = make_count_features(probability, external, kolf, availability, prevalence)
    y = label.sum(1)

    folds = np.array_split(np.random.default_rng(44).permutation(len(y)), 5)
    oof = np.zeros(len(y), np.float64)
    for fold, va in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(y)), va)
        model = new_model(100 + fold)
        model.fit(x[tr], np.log1p(y[tr]))
        oof[va] = np.expm1(model.predict(x[va]))

    metrics = {
        "spearman": float(spearmanr(y, oof).statistic),
        "pearson": float(pearsonr(y, oof).statistic),
        "mae_count": float(np.abs(y - oof).mean()),
        "true_min_median_mean_max": [
            float(y.min()),
            float(np.median(y)),
            float(y.mean()),
            float(y.max()),
        ],
        "pred_min_median_mean_max": [
            float(oof.min()),
            float(np.median(oof)),
            float(oof.mean()),
            float(oof.max()),
        ],
        "prevalence": prevalence,
    }

    # Fit the deployable calibrator on all out-of-fold head features.
    model = new_model(991)
    model.fit(x, np.log1p(y))

    final_prob = np.load(
        paths.artifacts / "de_probability_kolf_kernel_final.npz", allow_pickle=True
    )
    prob_map = {
        str(g): p for g, p in zip(final_prob["genes"], final_prob["probability"])
    }
    p_all = np.stack([prob_map[g] for g in all_names]).astype(np.float32)
    kolf_all = np.zeros_like(z["FP"][0], dtype=np.float32)
    for row, gene in enumerate(all_names):
        source_row = lookup.get(str(gene))
        if source_row is not None and bool(kz["mask"][source_row]):
            kolf_all[row] = kz["E"][source_row]
    availability_all = np.column_stack(
        [z["fp_mask"][0], np.any(np.abs(kolf_all) > 0, axis=1)]
    ).astype(np.float32)
    x_all = make_count_features(
        p_all, z["FP"][0].astype(np.float32), kolf_all, availability_all, prevalence
    )
    count = np.expm1(model.predict(x_all)).clip(1, len(z["panel"]))

    joblib.dump(
        {
            "model": model,
            "prevalence": prevalence,
            "feature_names": "distribution summaries",
        },
        paths.artifacts / "de_count_model.joblib",
    )
    np.savez_compressed(
        paths.artifacts / "de_count_prediction.npz",
        genes=all_names,
        predicted_count=count.astype(np.float32),
        train_targets=names,
        oof_predicted_count=oof.astype(np.float32),
        true_count=y.astype(np.float32),
    )
    (paths.artifacts / "de_count_cv.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(
        "all-target predicted count q10/median/q90", np.quantile(count, [0.1, 0.5, 0.9])
    )


if __name__ == "__main__":
    main()
