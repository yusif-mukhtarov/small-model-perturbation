"""Fit the canonical external+KOLF H1 DE-propensity transfer model.

Paper correspondence: Section 5.5, "Differential-expression heads", and
Appendix F.
"""

from __future__ import annotations

import numpy as np

from virtualcell.core import training_data
from virtualcell.core.transfer_utils import normalize_rows, soft_neighbors
from virtualcell.runtime import runtime_paths


def main():
    paths = runtime_paths()
    z = training_data.build()
    train_idx = z["eff_gene_idx"]
    all_names = z["all_genes"].astype(str)
    train_names = all_names[train_idx]
    labels = np.load(paths.cache / "h1_train_de_labels.npz", allow_pickle=True)
    label_map = {str(g): m for g, m in zip(labels["targets"], labels["significant"])}
    y = np.stack([label_map[g] for g in train_names]).astype(np.float32)

    kz = np.load(paths.cache / "kolf_rows.npz", allow_pickle=True)
    kmap = {str(g): i for i, g in enumerate(kz["genes"].astype(str))}
    kolf = np.zeros((len(all_names), len(z["panel"])), np.float64)
    for i, name in enumerate(all_names):
        j = kmap.get(name)
        if j is not None and bool(kz["mask"][j]):
            kolf[i] = kz["E"][j]

    def rep(index):
        ext = normalize_rows(z["FP"][0, index].astype(np.float64))
        kk = normalize_rows(kolf[index])
        return normalize_rows(np.concatenate([ext, kk], 1))

    train_rep = rep(train_idx)
    all_rep = rep(np.arange(len(all_names)))
    probability = soft_neighbors(all_rep @ train_rep.T, y, k=120, temp=0.1).astype(
        np.float32
    )
    np.savez_compressed(
        paths.artifacts / "de_probability_kolf_kernel_final.npz",
        genes=all_names,
        panel=z["panel"],
        probability=probability,
        train_targets=train_names,
        k=np.int32(120),
        temperature=np.float32(0.1),
        representation=np.array("normalized concat: external and KOLF2.1J NTC z score"),
    )
    print(
        "saved KOLF-augmented kernel DE probability",
        probability.shape,
        "q01/median/q99",
        np.quantile(probability, [0.01, 0.5, 0.99]),
    )


if __name__ == "__main__":
    main()
