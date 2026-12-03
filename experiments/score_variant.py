"""Score one delta artifact of a fitted run with the canonical evaluator.

The DE heads, calibration and cell construction are those of the fitted run,
so only the response predictor differs from the canonical row.

Usage: python score_variant.py RUN_DIR MANIFEST NAME [SPLIT] [RESPONSE_SEED]
"""

import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    run, manifest, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    split = sys.argv[4] if len(sys.argv) > 4 else "test"
    seed = sys.argv[5] if len(sys.argv) > 5 else "0"
    m = json.loads(manifest.read_text())
    real = Path(m["test_cells" if split == "test" else "validation_cells"])
    real = real if real.is_absolute() else manifest.parent / real
    products = json.loads((run / "products.json").read_text())
    out = run / "results" / f"{name}_{split}_seed{seed}"
    if (out / "summary.json").exists():
        print(f"exists {out}")
        return
    env = dict(os.environ, VIRTUALCELL_RUN_DIR=str(run), VIRTUALCELL_MANIFEST=str(run / "resolved_manifest.json"))
    delta = run / "artifacts" / ("delta_canonical.npz" if name == "canonical" else f"delta_{name}.npz")
    subprocess.run(
        [sys.executable, "-u", "-m", "virtualcell.core.evaluation", "--delta", str(delta), "--split", split,
         "--real-data", str(real), "--out-dir", str(out), "--de-probability", products["de_probability"],
         "--de-count", products["de_count"], "--response-seed", seed],
        check=True, env=env,
    )


if __name__ == "__main__":
    main()
