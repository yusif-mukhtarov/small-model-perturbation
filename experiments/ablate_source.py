"""Remove one source profile from a prepared run before refitting it.

no_kolf      zeroes every KOLF2.1J row and its availability mask.
no_external  marks every external-profile row as unmeasured (count 0), so the
             training cache treats all perturbations as lacking an external
             profile.

Run this on a fresh run directory whose cache already holds external.npz and
kolf_rows.npz (copy them from a fitted run), then refit with
`virtualcell run-all --run-dir RUN_DIR`. Every model component is retrained.

Usage: python ablate_source.py {no_kolf,no_external} RUN_DIR
"""

import sys
from pathlib import Path

import numpy as np


def main():
    source, run = sys.argv[1], Path(sys.argv[2])
    cache = run / "cache"
    if source == "no_kolf":
        path = cache / "kolf_rows.npz"
        z = dict(np.load(path, allow_pickle=True))
        z["E"] = np.zeros_like(z["E"])
        z["mask"] = np.zeros_like(z["mask"], dtype=bool)
    elif source == "no_external":
        path = cache / "external.npz"
        z = dict(np.load(path, allow_pickle=True))
        z["counts"] = np.zeros_like(z["counts"])
    else:
        raise SystemExit(f"unknown source removal {source!r}")
    np.savez_compressed(path, **z)
    print(f"ablated {source}: rewrote {path}")


if __name__ == "__main__":
    main()
