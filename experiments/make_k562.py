"""Second target cell line: K562 (Replogle et al. 2022 genome-wide CRISPRi screen).

The target perturbations are the VCC perturbations that the K562 screen measures
with at least 50 cells. They are split into three folds; each fold holds out a
third of them, and the remaining perturbations are divided 3:1 into training and
calibration, mirroring the official 150/50/100 design.

External sources never include K562: H1 (all 300 VCC perturbations), RPE1, and
the Jiang screens with their K562 cells removed. The K562 essential screen is
the same cell line and is excluded. All model constants stay at their H1 values.

Every file keeps the format the package expects: training cells as
log1p(raw counts), calibration/test cells as raw counts, the same controls in
every file, and columns target_gene / batch.
"""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

CONTROL = "non-targeting"


def is_ctrl(x):
    x = str(x).lower()
    return x in {"control", "non-targeting", "non_targeting"} or x.startswith("non-target")


def counts_csv(adata, perts, path):
    tg = adata.obs.target_gene.astype(str)
    totals = np.asarray(adata.X.sum(1)).ravel()
    rows = [(p, int((tg == p).sum()), float(np.median(totals[(tg == p).values]))) for p in perts]
    pd.DataFrame(rows, columns=["target_gene", "n_cells", "median_umi_per_cell"]).to_csv(path, index=False)


def stratified_take(perts, n_cells, k, rng):
    order = sorted(perts, key=lambda p: n_cells[p])
    bins = np.array_split(np.arange(len(order)), k)
    return sorted(order[rng.choice(b)] for b in bins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gwps", type=Path, required=True)
    ap.add_argument("--vcc-targets", type=Path, required=True)
    ap.add_argument("--base-manifest", type=Path, required=True)
    ap.add_argument("--kolf", type=Path, required=True, help="kolf_rows.npz on the H1 panel")
    ap.add_argument("--external-local", nargs="+", required=True)
    ap.add_argument("--external-count", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-controls", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    # The manifests must hold absolute paths: a relative entry is resolved
    # against the manifest's own directory when it is loaded.
    a.out = a.out.resolve()
    external_local = [str(Path(p).resolve()) for p in a.external_local]
    external_count = [str(Path(p).resolve()) for p in a.external_count]
    rng = np.random.default_rng(a.seed)

    vcc = set(a.vcc_targets.read_text().split())
    src = ad.read_h5ad(a.gwps, backed="r")
    pert = src.obs.perturbation.astype(str).values
    ctrl = np.array([is_ctrl(p) for p in pert])
    vc = pd.Series(pert[~ctrl]).value_counts()
    targets = sorted(set(vc[vc >= 50].index) & vcc)
    print(f"K562 targets: {len(targets)} VCC perturbations with >=50 cells", flush=True)

    ctrl_rows = np.sort(rng.choice(np.flatnonzero(ctrl), a.n_controls, replace=False))
    pert_rows = np.flatnonzero(np.isin(pert, targets))
    rows = np.sort(np.concatenate([ctrl_rows, pert_rows]))
    cells = src[rows].to_memory()
    del src
    cells.X = sp.csr_matrix(cells.X, dtype=np.float32)
    cells.obs = pd.DataFrame(
        {
            "target_gene": [CONTROL if is_ctrl(p) else p for p in cells.obs.perturbation.astype(str)],
            "batch": cells.obs["batch"].astype(str).values,
        },
        index=cells.obs_names,
    )
    cells.var = cells.var[[]].copy()
    n_cells = cells.obs.target_gene.value_counts().to_dict()
    tg = cells.obs.target_gene.values
    controls = cells[tg == CONTROL]

    order = sorted(targets, key=lambda p: n_cells[p])
    fold_of = {}
    for i in range(0, len(order), 3):
        group = order[i : i + 3]
        for f, p in zip(rng.permutation(3), group):
            fold_of[p] = int(f)

    # KOLF z-scores are stored on the H1 panel; realign them to the K562 panel.
    kz = np.load(a.kolf, allow_pickle=True)
    col = {g: i for i, g in enumerate(kz["panel"].astype(str))}
    panel = np.asarray(cells.var_names).astype(str)
    src_cols = np.array([col.get(g, -1) for g in panel])
    E = np.zeros((len(kz["genes"]), len(panel)), np.float32)
    E[:, src_cols >= 0] = kz["E"][:, src_cols[src_cols >= 0]]
    a.out.mkdir(parents=True, exist_ok=True)
    kolf_out = a.out / "kolf_rows_k562.npz"
    np.savez_compressed(kolf_out, panel=panel, genes=kz["genes"], E=E, mask=kz["mask"])
    print(f"KOLF realigned: {int((src_cols >= 0).sum())}/{len(panel)} K562 genes on the H1 panel", flush=True)

    base = json.loads(a.base_manifest.read_text())
    folds = {}
    for f in range(3):
        test = sorted(p for p in targets if fold_of[p] == f)
        rest = [p for p in targets if fold_of[p] != f]
        cal = stratified_take(rest, n_cells, round(len(rest) / 4), rng)
        train = sorted(set(rest) - set(cal))
        folds[f] = {"train": train, "validation": cal, "test": test}
        d = a.out / f"k562_fold{f}"
        d.mkdir(parents=True, exist_ok=True)
        for split, perts in folds[f].items():
            part = ad.concat([cells[np.isin(tg, perts)], controls])
            part.var = cells.var.copy()
            part.obs_names_make_unique()
            if split == "train":
                part.X = part.X.copy()
                part.X.data = np.log1p(part.X.data.astype(np.float64)).astype(np.float32)
                part.write_h5ad(d / "adata_Training_log1p.h5ad")
            else:
                cap = "Validation" if split == "validation" else "Test"
                part.write_h5ad(d / f"adata_{cap}.h5ad")
                counts_csv(part, perts, d / f"pert_counts_{cap}.csv")
        m = dict(base)
        m.update(
            h1_training_cells=str(d / "adata_Training_log1p.h5ad"),
            validation_cells=str(d / "adata_Validation.h5ad"),
            test_cells=str(d / "adata_Test.h5ad"),
            validation_targets=str(d / "pert_counts_Validation.csv"),
            test_targets=str(d / "pert_counts_Test.csv"),
            external_profiles={"local_h5ads": external_local, "count_h5ads": external_count},
            kolf_profiles=str(kolf_out),
        )
        (d / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
        (d / "fold.json").write_text(json.dumps(folds[f], indent=2) + "\n")
        print(f"k562 fold {f}: train {len(train)} cal {len(cal)} test {len(test)}", flush=True)
    (a.out / "k562_folds.json").write_text(json.dumps({"seed": a.seed, **{str(k): v for k, v in folds.items()}}, indent=2) + "\n")


if __name__ == "__main__":
    main()
