import numpy as np

from virtualcell.core.de_count import prevalence_adjustment
from virtualcell.core.direct_neural import cross_multiview_kernel, self_zero
from virtualcell.core.transfer_utils import normalize_rows


def test_normalize_rows_handles_zero_rows():
    values = np.asarray([[3.0, 4.0], [0.0, 0.0]])
    result = normalize_rows(values)
    np.testing.assert_allclose(result[0], [0.6, 0.8])
    np.testing.assert_array_equal(result[1], [0.0, 0.0])


def test_self_zero_removes_target_coordinate():
    panel = np.asarray(["A", "B", "C"])
    result = self_zero(np.ones((2, 3)), np.asarray(["B", "missing"]), panel)
    np.testing.assert_array_equal(result[0], [1.0, 0.0, 1.0])
    np.testing.assert_array_equal(result[1], [1.0, 1.0, 1.0])


def test_kernel_uses_fixed_paper_divisor():
    train = [np.asarray([[1.0, 0.0], [0.0, 1.0]])]
    query = [np.asarray([[1.0, 0.0]])]
    train_kernel, query_kernel = cross_multiview_kernel(
        train,
        query,
        np.asarray(["x", "y"]),
        np.asarray(["z"]),
        np.asarray(["a", "b"]),
        (4.0,),
        normalization_total=6.0,
        zero_target_coordinate=False,
    )
    np.testing.assert_allclose(train_kernel, np.eye(2) * 4.0 / 6.0)
    np.testing.assert_allclose(query_kernel, [[4.0 / 6.0, 0.0]])


def test_prevalence_adjustment_is_bounded():
    result = prevalence_adjustment(np.asarray([0.0, 0.5, 1.0]), 0.1)
    assert np.all(np.diff(result) >= 0)
    np.testing.assert_allclose(result[[0, -1]], [0.0, 1.0])
