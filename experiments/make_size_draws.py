"""Repeated random draws of the H1 training set at reduced sizes.

Each draw keeps n of the 150 official training perturbations (uniformly at
random) plus all training controls; validation/test stay official. Writes a
training file, in the same storage (raw or log1p counts) as the input, and a
manifest per draw. The draw seeds are fixed (1000 * n + draw).

Usage: python make_size_draws.py --training H1_TRAINING_H5AD --manifest M --out DIR --sizes 25 50 100 --draws 3
"""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np

CONTROL = "non-targeting"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--training", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100])
    ap.add_argument("--draws", type=int, default=3)
    a = ap.parse_args()
    # The manifests must hold absolute paths: a relative entry is resolved
    # against the manifest's own directory when it is loaded.
    a.out = a.out.resolve()
    x = ad.read_h5ad(a.training, backed="r")
    tg = x.obs.target_gene.astype(str).values
    perts = sorted(set(tg) - {CONTROL})
    assert len(perts) == 150
    base = json.loads(a.manifest.read_text())
    for n in a.sizes:
        for d in range(1, a.draws + 1):
            out = a.out / f"n{n}_d{d}"
            if (out / "manifest.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            keep = sorted(np.random.default_rng(1000 * n + d).choice(perts, n, replace=False))
            rows = np.flatnonzero(np.isin(tg, keep) | (tg == CONTROL))
            x[rows].to_memory().write_h5ad(out / "adata_Training.h5ad")
            m = dict(base, h1_training_cells=str(out / "adata_Training.h5ad"))
            (out / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
            (out / "perturbations.json").write_text(json.dumps(keep, indent=2) + "\n")
            print(f"n={n} draw {d}: {len(rows)} cells", flush=True)


if __name__ == "__main__":
    main()
