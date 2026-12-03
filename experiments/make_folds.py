"""Build cross-validation folds over all 300 H1 perturbations.

Fold A is the official split (150 train / 50 validation / 100 test).
Folds B and C split the 200 official train+validation perturbations into two
held-out sets of 100, balanced on cell count. For each of B and C, the other
200 perturbations are divided into 150 training and 50 calibration
perturbations, mirroring the official 150/50/100 design.

Every file keeps the format the package expects:
training cells as log1p(raw counts), validation/test cells as raw counts, and
the same 38,176 control cells in every file.
"""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

CONTROL = "non-targeting"


def pert_sets(train, val, test):
    names = lambda a: sorted(set(a.obs.target_gene.astype(str)) - {CONTROL})
    return names(train), names(val), names(test)


def balanced_halves(perts, n_cells, rng):
    """Pair perturbations of adjacent cell count; split each pair at random."""
    order = sorted(perts, key=lambda p: n_cells[p])
    first, second = [], []
    for i in range(0, len(order), 2):
        pair = order[i : i + 2]
        rng.shuffle(pair)
        first.append(pair[0])
        if len(pair) > 1:
            second.append(pair[1])
    return sorted(first), sorted(second)


def stratified_take(perts, n_cells, k, rng):
    """Take k perturbations spread evenly over the cell-count distribution."""
    order = sorted(perts, key=lambda p: n_cells[p])
    bins = np.array_split(np.arange(len(order)), k)
    return sorted(order[rng.choice(b)] for b in bins)


def counts_csv(adata, perts, path):
    tg = adata.obs.target_gene.astype(str)
    totals = np.asarray(adata.X.sum(1)).ravel()
    rows = []
    for p in perts:
        m = (tg == p).values
        rows.append((p, int(m.sum()), float(np.median(totals[m]))))
    pd.DataFrame(rows, columns=["target_gene", "n_cells", "median_umi_per_cell"]).to_csv(
        path, index=False
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True, help="official manifest")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    # The manifests must hold absolute paths: a relative entry is resolved
    # against the manifest's own directory when it is loaded.
    a.out = a.out.resolve()

    # Backed reads: only the rows of the part being written are materialized.
    train = ad.read_h5ad(a.raw_dir / "adata_Training.h5ad", backed="r")  # raw counts
    val = ad.read_h5ad(a.raw_dir / "adata_Validation.h5ad", backed="r")
    test = ad.read_h5ad(a.raw_dir / "adata_Test.h5ad", backed="r")
    T0, V0, H0 = pert_sets(train, val, test)
    assert (len(T0), len(V0), len(H0)) == (150, 50, 100)
    var = test.var[[]].copy()
    for x in (train, val):
        assert list(x.var_names) == list(test.var_names)
    sources = (train, val, test)
    labels = [x.obs.target_gene.astype(str).values for x in sources]
    n_cells = pd.Series(np.concatenate([l[l != CONTROL] for l in labels])).value_counts().to_dict()

    def cells(perts):
        """Perturbed cells of `perts` from whichever file holds them, plus the test controls."""
        parts = [x[np.flatnonzero(np.isin(l, list(perts)))].to_memory() for x, l in zip(sources, labels)]
        parts.append(test[np.flatnonzero(labels[2] == CONTROL)].to_memory())
        part = ad.concat([p for p in parts if p.n_obs], join="outer", merge="first")
        part.var = var
        part.obs_names_make_unique()
        return part

    rng = np.random.default_rng(a.seed)
    B, C = balanced_halves(T0 + V0, n_cells, rng)
    folds = {}
    for name, held, rest in (("B", B, H0 + C), ("C", C, H0 + B)):
        cal = stratified_take(rest, n_cells, 50, rng)
        tr = sorted(set(rest) - set(cal))
        folds[name] = {"train": tr, "validation": cal, "test": sorted(held)}

    base = json.loads(a.manifest.read_text())
    for name, f in folds.items():
        assert len(f["train"]) == 150 and len(f["validation"]) == 50 and len(f["test"]) == 100
        assert not (set(f["train"]) & set(f["test"])) and not (set(f["validation"]) & set(f["test"]))
        d = a.out / f"fold{name}"
        d.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation", "test"):
            part = cells(f[split])
            if split == "train":
                part.X = part.X.copy()
                part.X.data = np.log1p(part.X.data.astype(np.float64)).astype(np.float32)
                part.write_h5ad(d / "adata_Training_log1p.h5ad")
            else:
                cap = split.capitalize() if split == "validation" else "Test"
                part.write_h5ad(d / f"adata_{cap}.h5ad")
                counts_csv(part, f[split], d / f"pert_counts_{cap}.csv")
        m = dict(base)
        m.update(
            h1_training_cells=str(d / "adata_Training_log1p.h5ad"),
            validation_cells=str(d / "adata_Validation.h5ad"),
            test_cells=str(d / "adata_Test.h5ad"),
            validation_targets=str(d / "pert_counts_Validation.csv"),
            test_targets=str(d / "pert_counts_Test.csv"),
        )
        (d / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
        (d / "fold.json").write_text(json.dumps(f, indent=2) + "\n")
        print(f"fold {name}: train {len(f['train'])} cal {len(f['validation'])} test {len(f['test'])}", flush=True)
    (a.out / "folds.json").write_text(
        json.dumps({"seed": a.seed, "A": {"train": T0, "validation": V0, "test": H0}, **folds}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
