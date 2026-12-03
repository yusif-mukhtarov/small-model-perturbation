"""Collect every scored result into one table, with paired per-perturbation tests.

For each run directory, every results/<name>_test_seed0 (and the canonical
test_seed0) is read. Rows: mean of the seven metrics, average rank within the
26 published entries (official split only), and for each metric a paired
Wilcoxon signed-rank test of canonical vs the row over held-out perturbations.

Usage: python aggregate.py OUT.csv RUN_DIR [RUN_DIR ...]
A run directory named "official" gets the average-rank column.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from virtualcell.ranking import METRICS as KEYS
from virtualcell.ranking import rank_summary

LOWER = {"mae"}


def per_pert(result_dir):
    path = result_dir / "results.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    key = "perturbation" if "perturbation" in df else df.columns[0]
    return df.set_index(key)


def main():
    out, runs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    rows = []
    for run in runs:
        res = run / "results"
        dirs = {"canonical": res / "test_seed0"}
        for d in sorted(res.glob("*_test_seed0")):
            dirs[d.name.replace("_test_seed0", "")] = d
        base = per_pert(dirs["canonical"]) if (dirs["canonical"] / "summary.json").exists() else None
        for name, d in dirs.items():
            if not (d / "summary.json").exists():
                continue
            s = json.loads((d / "summary.json").read_text())
            pp = per_pert(d)
            # Perturbations without significant genes give NaN LFC/AUPRC; average the rest.
            for v in KEYS.values():
                if not np.isfinite(s[v]) and pp is not None and v in pp:
                    s[v] = float(np.nanmean(pp[v].astype(float)))
            row = {"run": run.name, "variant": name, **{k: s[v] for k, v in KEYS.items()}}
            if run.name == "official":
                row["avg_rank"] = rank_summary(s)[0]
            if base is not None and pp is not None and name != "canonical":
                common = base.index.intersection(pp.index)
                for k, v in KEYS.items():
                    if k != "DEG" and v in base and v in pp:  # DEG Spearman is one value per split
                        a, b = base.loc[common, v].astype(float), pp.loc[common, v].astype(float)
                        diff = ((b - a) if v in LOWER else (a - b)).to_numpy()  # >0: canonical better
                        ok = np.isfinite(diff) & (diff != 0)
                        row[f"win_{k}"] = float((diff[ok] > 0).mean())
                        row[f"p_{k}"] = float(wilcoxon(diff[ok]).pvalue) if (diff[ok] != 0).any() else 1.0
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.precision", 4):
        print(df)


if __name__ == "__main__":
    main()
