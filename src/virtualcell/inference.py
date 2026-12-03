"""Export one fitted perturbation prediction without running cell-level scoring."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from virtualcell.core.evaluation import MEAN_ABSOLUTE_RESPONSE


def infer_one(run_directory: Path, gene: str, output_path: Path) -> Path:
    """Write the predicted genome-wide response for one perturbation."""

    run_directory = run_directory.expanduser().resolve()
    products = json.loads((run_directory / "products.json").read_text())
    delta = np.load(products["delta"], allow_pickle=True)
    probability = np.load(products["de_probability"], allow_pickle=True)
    counts = np.load(products["de_count"], allow_pickle=True)

    delta_index = {str(name): index for index, name in enumerate(delta["genes"])}
    probability_index = {
        str(name): index for index, name in enumerate(probability["genes"])
    }
    count_index = {str(name): index for index, name in enumerate(counts["genes"])}
    if gene not in delta_index:
        available = ", ".join(sorted(delta_index)[:10])
        raise KeyError(
            f"{gene!r} was not among this run's 150 validation/test perturbations. "
            f"Examples: {available}"
        )

    # The same calibration as scoring (evaluation.load_delta): the mean absolute
    # response over all predicted perturbations is MEAN_ABSOLUTE_RESPONSE.
    effects = delta["E"].astype(np.float32)
    raw_mean = np.abs(effects).mean()
    scale = MEAN_ABSOLUTE_RESPONSE / raw_mean if raw_mean > 0 else 1.0
    effect = effects[delta_index[gene]] * scale
    propensity = probability["probability"][probability_index[gene]]
    predicted_count = float(counts["predicted_count"][count_index[gene]])
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["target_gene", "readout_gene", "predicted_delta", "de_propensity"]
        )
        for readout, value, chance in zip(delta["panel"], effect, propensity):
            writer.writerow([gene, str(readout), float(value), float(chance)])
    metadata_path = output_path.with_suffix(output_path.suffix + ".json")
    metadata_path.write_text(
        json.dumps(
            {
                "target_gene": gene,
                "predicted_significant_gene_count": predicted_count,
                "n_readout_genes": len(effect),
                "mean_absolute_response": MEAN_ABSOLUTE_RESPONSE,
                "calibration_scale": float(scale),
                "prediction_csv": str(output_path),
            },
            indent=2,
        )
        + "\n"
    )
    return output_path
