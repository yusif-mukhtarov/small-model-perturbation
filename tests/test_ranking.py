import json
from pathlib import Path

import numpy as np
import pytest

from virtualcell.ranking import (
    METRICS,
    metric_ranks,
    published_results,
    rank_summary,
)

REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "virtualcell"
    / "resources"
    / "reference_metrics.json"
)


def test_pool_has_26_complete_entries():
    pool = published_results()
    assert len(pool) == 26
    assert not pool[list(METRICS)].isna().any().any()


def test_recomputed_ranks_match_published_ranks():
    # Paper, Table 2 caption: before our entry is added, the recomputed average
    # ranks reproduce all 26 published values within 0.05.
    pool = published_results()
    recomputed = metric_ranks(pool).mean(axis=1)
    difference = np.abs(recomputed - pool["published_average_rank"])
    assert difference.max() < 0.05


def test_paper_test_results_rank_8_43():
    reference = json.loads(REFERENCE.read_text())
    average, ranks = rank_summary(reference["test"])
    assert round(average, 2) == reference["test_average_rank"] == 8.43
    assert set(ranks) == set(METRICS)


def test_public_rebuild_ranks_8_43():
    rebuild = {
        "overlap_at_N": 0.2302124052248477,
        "discrimination_score_l1": 0.7547,
        "mae": 0.081417893236503,
        "de_spearman_sig": 0.6249883738053154,
        "de_spearman_lfc_sig": 0.4456210285055993,
        "pr_auc": 0.24657315961727952,
        "pearson_delta": 0.2570353287039325,
    }
    average, _ = rank_summary(rebuild)
    assert round(average, 2) == 8.43


def test_undefined_metric_is_rejected_by_name():
    reference = json.loads(REFERENCE.read_text())
    summary = dict(reference["test"], pr_auc=float("nan"))
    with pytest.raises(ValueError, match="pr_auc"):
        rank_summary(summary)
