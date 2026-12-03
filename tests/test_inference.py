import csv
import json

import numpy as np
import pytest

from virtualcell.core.evaluation import MEAN_ABSOLUTE_RESPONSE
from virtualcell.inference import infer_one


def test_exported_prediction_uses_the_scoring_calibration(tmp_path):
    run = tmp_path / "run"
    (run / "artifacts").mkdir(parents=True)
    genes = np.asarray(["AASS", "TAZ"])
    panel = np.asarray(["g1", "g2", "g3"])
    effects = np.asarray([[0.5, -0.25, 0.0], [1.0, 0.0, 0.25]], np.float32)
    paths = {name: run / "artifacts" / f"{name}.npz" for name in ("delta", "prob", "count")}
    np.savez(paths["delta"], genes=genes, panel=panel, E=effects)
    np.savez(paths["prob"], genes=genes, probability=np.full((2, 3), 0.2, np.float32))
    np.savez(paths["count"], genes=genes, predicted_count=np.asarray([2.0, 1.0], np.float32))
    (run / "products.json").write_text(
        json.dumps(
            {
                "delta": str(paths["delta"]),
                "de_probability": str(paths["prob"]),
                "de_count": str(paths["count"]),
            }
        )
    )

    output = infer_one(run, "AASS", tmp_path / "AASS.csv")

    scale = MEAN_ABSOLUTE_RESPONSE / np.abs(effects).mean()
    with output.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["readout_gene"] for row in rows] == list(panel)
    np.testing.assert_allclose(
        [float(row["predicted_delta"]) for row in rows], effects[0] * scale, rtol=1e-6
    )
    metadata = json.loads((tmp_path / "AASS.csv.json").read_text())
    assert metadata["calibration_scale"] == pytest.approx(float(scale))
    assert metadata["predicted_significant_gene_count"] == 2.0


def test_unknown_perturbation_is_rejected(tmp_path):
    run = tmp_path / "run"
    (run / "artifacts").mkdir(parents=True)
    path = run / "artifacts" / "delta.npz"
    np.savez(path, genes=np.asarray(["AASS"]), panel=np.asarray(["g1"]), E=np.ones((1, 1)))
    (run / "products.json").write_text(
        json.dumps({"delta": str(path), "de_probability": str(path), "de_count": str(path)})
    )
    with pytest.raises(KeyError, match="MISSING"):
        infer_one(run, "MISSING", tmp_path / "out.csv")
