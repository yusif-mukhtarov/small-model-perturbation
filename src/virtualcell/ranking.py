"""Average rank of a scored run among the published H1 test results.

The comparison pool holds the 26 entries whose per-metric H1 test results are
published in Table B1 of Zhang et al. (2026), "Lingshu-Cell: A generative
cellular world model for transcriptome modeling toward virtual cells"
(arXiv:2603.25240). Each run is inserted alone into this pool, so it is ranked
among 27 systems, as in Table 2 of the paper.

Every metric is ranked separately with competition ranking (ties share the
minimum rank). Lower mean absolute error ranks higher; for every other metric
a higher value ranks higher. The average rank is the mean of the seven ranks.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

RESOURCE_DIRECTORY = Path(__file__).resolve().parent / "resources"
PUBLISHED_RESULTS = RESOURCE_DIRECTORY / "published_h1_test_results.csv"

# Paper column name -> key in a run's summary.json.
METRICS = {
    "DES": "overlap_at_N",
    "PDS": "discrimination_score_l1",
    "MAE": "mae",
    "DEG": "de_spearman_sig",
    "LFC": "de_spearman_lfc_sig",
    "AUPRC": "pr_auc",
    "Pearson": "pearson_delta",
}
LOWER_IS_BETTER = frozenset({"MAE"})


def published_results(path: Path = PUBLISHED_RESULTS) -> pd.DataFrame:
    """Load the 26 published entries with one column per metric."""

    return pd.read_csv(path)


def metric_ranks(table: pd.DataFrame) -> pd.DataFrame:
    """Rank every row of ``table`` on each metric (1 = best)."""

    return pd.DataFrame(
        {
            metric: table[metric].rank(
                ascending=metric in LOWER_IS_BETTER, method="min"
            )
            for metric in METRICS
        }
    )


def rank_summary(
    summary: dict, pool: pd.DataFrame | None = None
) -> tuple[float, dict[str, int]]:
    """Return the average rank and per-metric ranks of one run in the pool."""

    pool = published_results() if pool is None else pool
    entry: dict[str, object] = {"team": "this run"}
    for metric, key in METRICS.items():
        value = float(summary[key])
        if not math.isfinite(value):
            raise ValueError(
                f"{key} is {value}; a run with an undefined metric cannot be ranked"
            )
        entry[metric] = value
    table = pd.concat([pool, pd.DataFrame([entry])], ignore_index=True)
    ranks = metric_ranks(table).iloc[-1]
    return float(ranks.mean()), {metric: int(ranks[metric]) for metric in METRICS}
