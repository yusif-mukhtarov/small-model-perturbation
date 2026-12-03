"""External sources for the K562 target: nothing measured in K562 may enter.

Writes Jiang screens without their K562 cells, and log1p copies of the H1
validation/test files so that all 300 H1 perturbations serve as one source
(profiles.local_effects expects log1p storage and a target_gene column).
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jiang", nargs="+", type=Path, required=True)
    ap.add_argument("--h1-raw", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for path in a.jiang:
        dest = a.out / f"{path.stem}_noK562.h5ad"
        if dest.exists():
            continue
        x = ad.read_h5ad(path, backed="r")
        keep = np.flatnonzero(x.obs.cell_type.astype(str).values != "K562")
        sub = x[keep].to_memory()
        sub.layers = {}
        sub.write_h5ad(dest)
        print(f"{path.name}: kept {len(keep)}/{x.n_obs} cells (K562 removed)", flush=True)
    for path in a.h1_raw:
        dest = a.out / f"{path.stem}_log1p.h5ad"
        if dest.exists():
            continue
        x = ad.read_h5ad(path)
        x.X = x.X.astype(np.float32)
        x.X.data = np.log1p(x.X.data)
        x.write_h5ad(dest)
        print(f"{path.name}: log1p copy written", flush=True)


if __name__ == "__main__":
    main()
