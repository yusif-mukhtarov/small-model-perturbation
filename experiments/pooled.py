"""Pool held-out perturbations across folds: paired tests and within-pool average rank.

For each variant, per-perturbation metrics of all folds are concatenated (each
perturbation is held out exactly once). Canonical is compared with every other
variant by a paired Wilcoxon signed-rank test. DEG Spearman exists only per
split, so it is averaged over folds. Average rank is computed per fold among
canonical and the six baselines (min-rank ties, MAE ascending) and averaged.

Usage: python pooled.py RUN_DIR [RUN_DIR ...]
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

M = ["overlap_at_N", "discrimination_score_l1", "mae", "de_spearman_lfc_sig", "pr_auc", "pearson_delta"]
SHORT = dict(zip(M, ["DES", "PDS", "MAE", "LFC", "AUPRC", "P"]))
BASELINES = ["b_mean", "b_external", "b_kolf", "b_ridge", "b_transpert_style", "b_linear"]


def load(run, name):
    d = run / "results" / ("test_seed0" if name == "canonical" else f"{name}_test_seed0")
    if not (d / "summary.json").exists():
        return None, None
    pp = pd.read_csv(d / "results.csv").set_index("perturbation")
    s = json.loads((d / "summary.json").read_text())
    return pp, s


def main():
    runs = [Path(p) for p in sys.argv[1:]]
    names = sorted({d.name.replace("_test_seed0", "") for r in runs for d in (r / "results").glob("*_test_seed0")})
    names = ["canonical"] + [n for n in names if n != "canonical"]
    per, deg, ranks = {}, {}, {n: [] for n in ["canonical"] + BASELINES}
    for n in names:
        parts = [load(r, n) for r in runs]
        if any(p is None for p, _ in parts):
            continue
        per[n] = pd.concat([p.add_prefix("") .assign(fold=r.name) for (p, _), r in zip(parts, runs)])
        deg[n] = float(np.mean([s["de_spearman_sig"] for _, s in parts]))
    for r in runs:
        rows = {}
        for n in ["canonical"] + BASELINES:
            pp, s = load(r, n)
            if pp is None:
                break
            rows[n] = {**{SHORT[m]: float(np.nanmean(pp[m])) for m in M}, "DEG": s["de_spearman_sig"]}
        else:
            df = pd.DataFrame(rows).T
            rk = pd.concat([df[c].rank(ascending=(c == "MAE"), method="min") for c in df], axis=1).mean(1)
            for n, v in rk.items():
                ranks[n].append(v)
    base = per["canonical"]
    out = []
    for n, pp in per.items():
        row = {"variant": n, "n": len(pp), **{SHORT[m]: float(np.nanmean(pp[m])) for m in M}, "DEG": deg[n]}
        if ranks.get(n):
            row["avg_rank7"] = float(np.mean(ranks[n]))
        if n != "canonical":
            idx = base.index.intersection(pp.index)
            for m in M:
                d = (pp.loc[idx, m] - base.loc[idx, m]) if m == "mae" else (base.loc[idx, m] - pp.loc[idx, m])
                d = d.to_numpy(float)
                d = d[np.isfinite(d) & (d != 0)]
                row[f"win_{SHORT[m]}"] = float((d > 0).mean()) if len(d) else np.nan
                row[f"p_{SHORT[m]}"] = float(wilcoxon(d).pvalue) if len(d) > 5 else np.nan
        out.append(row)
    df = pd.DataFrame(out)
    with pd.option_context("display.width", 260, "display.max_columns", 40, "display.precision", 4):
        print(df.to_string(index=False))
    df.to_csv(Path(runs[0]).parent / f"pooled_{'_'.join(r.name for r in runs)}.csv", index=False)


if __name__ == "__main__":
    main()
