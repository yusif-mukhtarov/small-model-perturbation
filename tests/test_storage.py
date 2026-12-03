import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from virtualcell.storage import LOG1P_COUNTS, RAW_COUNTS, matrix_storage


def counts(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.poisson(3.0, size=(40, 30)).astype(np.float32)


@pytest.mark.parametrize("to_matrix", [np.asarray, sp.csr_matrix])
def test_raw_counts_are_detected(to_matrix):
    adata = ad.AnnData(X=to_matrix(counts()))
    assert matrix_storage(adata) == RAW_COUNTS


@pytest.mark.parametrize("to_matrix", [np.asarray, sp.csr_matrix])
def test_log1p_counts_are_detected(to_matrix):
    adata = ad.AnnData(X=to_matrix(np.log1p(counts())))
    assert matrix_storage(adata) == LOG1P_COUNTS


def test_backed_file_is_read(tmp_path):
    path = tmp_path / "cells.h5ad"
    ad.AnnData(X=sp.csr_matrix(counts())).write_h5ad(path)
    assert matrix_storage(ad.read_h5ad(path, backed="r")) == RAW_COUNTS


def test_large_non_integer_values_are_rejected():
    adata = ad.AnnData(X=counts() * 1000.5)
    with pytest.raises(ValueError, match="non-integer"):
        matrix_storage(adata)


def test_negative_values_are_rejected():
    adata = ad.AnnData(X=np.log1p(counts()) - 1.0)
    with pytest.raises(ValueError, match="negative"):
        matrix_storage(adata)
