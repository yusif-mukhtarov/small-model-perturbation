"""Create strict whole-perturbation OOF targets for the canonical DE head.

Paper correspondence: Section 5.5, "Differential-expression heads", and
Appendix F.
"""

from __future__ import annotations

import numpy as np

from virtualcell.core import training_data
from virtualcell.core.transfer_utils import align_kolf, normalize_rows, soft_neighbors
from virtualcell.runtime import runtime_paths


def main() -> None:
    paths = runtime_paths()
    data = training_data.build()
    indices = data["eff_gene_idx"]
    names = data["all_genes"].astype(str)[indices]
    panel = data["panel"].astype(str)
    labels = np.load(paths.cache / "h1_train_de_labels.npz", allow_pickle=True)
    label_map = {
        str(g): label for g, label in zip(labels["targets"], labels["significant"])
    }
    y = np.stack([label_map[gene] for gene in names]).astype(np.float32)

    external = normalize_rows(data["FP"][0, indices].astype(np.float64))
    kolf = normalize_rows(align_kolf(names, panel, paths.cache / "kolf_rows.npz"))
    representation = normalize_rows(np.concatenate([external, kolf], axis=1))
    folds = np.array_split(np.random.default_rng(44).permutation(len(names)), 5)
    probability = np.zeros_like(y)
    for fold, validation in enumerate(folds, start=1):
        train = np.setdiff1d(np.arange(len(names)), validation)
        similarity = representation[validation] @ representation[train].T
        probability[validation] = soft_neighbors(similarity, y[train], k=120, temp=0.1)
        print(f"fold {fold}/5", flush=True)

    np.savez_compressed(
        paths.artifacts / "de_probability_kolf_kernel_cv.npz",
        targets=names,
        panel=panel,
        probability=probability,
        label=y,
        representation=np.array("external+KOLF; 120-neighbour cosine transfer"),
    )


if __name__ == "__main__":
    main()
