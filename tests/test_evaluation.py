import anndata as ad
import numpy as np
import pandas as pd

from virtualcell.core.evaluation import build_pred


def scored_file():
    control = np.asarray([1.0, 2.0, 3.0, 4.0], np.float32)
    targets = ["non-targeting"] * 6 + ["A"] * 5 + ["B"] * 3
    batches = ["b1", "b2"] * 7
    obs = pd.DataFrame({"target_gene": targets, "batch": batches})
    obs.index = obs.index.astype(str)
    return ad.AnnData(X=np.tile(control, (len(targets), 1)), obs=obs), control


def test_construction_preserves_the_response_on_average():
    areal, control = scored_file()
    shift = np.asarray([0.5, -0.4, 0.3, 0.0], np.float32)
    probability = {"A": np.asarray([0.9, 0.1, 0.5, 0.2], np.float32)}
    pred = build_pred(areal, {"A": shift}, 100.0, probability, {"A": 1.0}, seed=3)
    rows = (areal.obs["target_gene"] == "A").to_numpy()
    np.testing.assert_allclose(pred.X[rows].mean(0) - control, shift, atol=1e-6)


def test_perturbations_without_prediction_are_listed():
    areal, control = scored_file()
    probability = {"A": np.full(4, 0.5, np.float32)}
    pred = build_pred(areal, {"A": np.zeros(4, np.float32)}, 100.0, probability, {"A": 2.0})
    assert pred.uns["perturbations_without_prediction"] == ["B"]
    rows = (areal.obs["target_gene"] == "B").to_numpy()
    np.testing.assert_array_equal(pred.X[rows], np.tile(control, (3, 1)))
