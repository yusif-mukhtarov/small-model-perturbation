"""Detect whether an expression matrix stores raw UMI counts or log1p counts.

The Arc H1 training file has been distributed in both forms, so the training
loaders check the storage before transforming it.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

RAW_COUNTS = "raw_counts"
LOG1P_COUNTS = "log1p_counts"

# log1p of any realistic UMI count is far below this value.
_LOG1P_CEILING = 20.0


def matrix_storage(adata, n_rows: int = 256) -> str:
    """Classify ``adata.X`` from rows spread evenly over the file.

    Raw UMI counts are integers. ``log1p(c)`` is never an integer for a
    positive count ``c`` and stays below 20 for any count seen in practice.
    Works for in-memory and backed (``backed="r"``) AnnData objects.
    """

    if adata.n_obs == 0:
        raise ValueError("cannot classify an empty expression matrix")
    rows = np.unique(
        np.linspace(0, adata.n_obs - 1, min(n_rows, adata.n_obs)).astype(np.int64)
    )
    block = adata.X[rows]
    values = block.data if sp.issparse(block) else np.asarray(block).ravel()
    values = np.asarray(values, dtype=np.float64)
    values = values[values != 0]
    if not values.size:
        raise ValueError("the sampled rows of the expression matrix are all zero")
    if np.any(values < 0):
        raise ValueError(
            "the expression matrix has negative values; expected raw counts "
            "or log1p counts"
        )
    if np.array_equal(values, np.round(values)):
        return RAW_COUNTS
    if values.max() < _LOG1P_CEILING:
        return LOG1P_COUNTS
    raise ValueError(
        "the expression matrix has non-integer values above "
        f"{_LOG1P_CEILING:g}; expected raw counts or log1p counts"
    )
