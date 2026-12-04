# A Small-Model Approach to Zero-Shot Perturbation Response Prediction

Code for the AAAI-27 paper by Yusif Mukhtarov, Aleksandr Sharipov and Igor Molybog.

- Paper: *Proceedings of the AAAI Conference on Artificial Intelligence*, 2027, to appear.
- Extended version with all appendices: link to be added.

The model predicts how H1 human embryonic stem cells respond to a CRISPR
interference perturbation that was never measured in H1. It learns from the 150
H1 training perturbations of the Arc Virtual Cell Challenge 2025 and from
measured responses of the same perturbations in other cell lines. On the
challenge's held-out H1 test split it has an average rank of 8.43 across seven
metrics, the best of 27 systems: our model and the 26 entries with published
per-metric results.

The model is small. In the release check, extracting the source profiles and
fitting every component took 21 minutes on 18 CPU cores, and no GPU is needed.
[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) gives the time and memory of each
step.

## How the model works

For each perturbation the model reads two source profiles: how the perturbation
changed gene expression in other cell lines. It predicts the H1 response from
them and adds that response to measured H1 control cells. The names below are
the ones used in the paper.

| Component | What it does | Code |
|---|---|---|
| Source profiles | The external profile averages responses from the Jiang et al. and Replogle et al. screens. The KOLF profile comes from the KOLF2.1J iPSC atlas. | [`core/profiles.py`](src/virtualcell/core/profiles.py), [`core/kolf.py`](src/virtualcell/core/kolf.py) |
| H1 responses | Mean normalized expression of each training perturbation minus the control mean. These are the training targets. | [`core/training_data.py`](src/virtualcell/core/training_data.py) |
| Direct model | Multi-view kernel ridge regression, with the KOLF view weighted four times the external view, averaged 0.7 to 0.3 with a per-gene ridge regression. | [`core/direct_neural.py`](src/virtualcell/core/direct_neural.py) |
| Neural model | Three small networks of 183,072 parameters each, fed profile summaries and the ESM2 embedding of the target gene. | [`core/direct_neural.py`](src/virtualcell/core/direct_neural.py) |
| Magnitude model | A second kernel ridge regression that predicts each response's mean absolute value. | [`core/direct_neural.py`](src/virtualcell/core/direct_neural.py) |
| DE heads | The probability head predicts which genes are differentially expressed from the 120 most similar training perturbations. The count head predicts how many, with extremely randomized trees. | [`core/de_probability.py`](src/virtualcell/core/de_probability.py), [`core/de_count.py`](src/virtualcell/core/de_count.py) |
| Construction and scoring | Adds the predicted response to sampled H1 control cells and scores them with `cell-eval`. | [`core/evaluation.py`](src/virtualcell/core/evaluation.py) |

Every constant is fixed in the code. The paper's appendix lists them all.

## Results

H1 test split, 100 perturbations and 170,846 cells, response seed 0. Average
rank is computed among the 26 published entries plus the scored run, with
`virtualcell rank`.

| Run | Average rank | DES | PDS | MAE | DEG Spearman | LFC Spearman | AUPRC | Pearson delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper, original run on an NVIDIA A10 GPU | 8.43 | 0.2295 | 0.7522 | 0.0814 | 0.6110 | 0.4446 | 0.2465 | 0.2556 |
| Rebuild from public data on an ARM CPU, October 2026 | 8.43 | 0.2302 | 0.7547 | 0.0814 | 0.6250 | 0.4456 | 0.2466 | 0.2570 |

Neural-network training is not bit-identical across hardware, so a rebuild
differs slightly from the paper. [docs/REPRODUCTION.md](docs/REPRODUCTION.md)
records each run, including the validation split.

## Repository layout

```text
.
├── src/virtualcell/          Python package and the `virtualcell` command
│   ├── core/                 model stages, run as separate processes
│   ├── resources/            data registry, ESM2 vectors, published results, R converter
│   ├── datasets.py           download and preparation of public data
│   ├── pipeline.py           prepare, train and evaluate
│   ├── ranking.py            average rank among the published entries
│   └── verification.py       comparison with the paper's values
├── experiments/              scripts for the appendix experiments
├── scripts/reproduce.sh      the full run in one command
├── docker/                   Python and R container definitions
├── docs/                     data, environment and reproduction records
└── tests/                    unit tests
```

## Installation

You need Linux, Python 3.12, about 66 GB of downloads, about 125 GB of free
disk and about 100 GB of memory for the largest steps. While the download step
rewrites a converted Jiang file, a second copy of that file is on disk, up to
16 GB more.

```bash
git clone https://github.com/yusif-mukhtarov/small-model-perturbation.git
cd small-model-perturbation
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install .
```

`requirements.txt` pins the exact versions of the reported runs. The first
`pip` line installs the CPU build of PyTorch. Without it, pip takes the default
Linux wheel, which bundles CUDA libraries and is several gigabytes. Skip that
line if you want the GPU build.

One data step converts five Seurat objects to H5AD and needs R 4.5 or newer:

```r
install.packages(c("Seurat", "BiocManager"))
BiocManager::install(c("SingleCellExperiment", "rhdf5", "HDF5Array", "anndataR"))
```

If you prefer containers, [docker/](docker/) builds both environments. See
[docs/DATASETS.md](docs/DATASETS.md) for the R container.

## Reproducing the paper

```bash
bash scripts/reproduce.sh
```

The script downloads the public data into `datasets/`, trains the model,
scores the validation and test splits and compares the result with the paper.
Downloads resume after an interruption. The same steps one at a time:

```bash
virtualcell download --data-dir datasets          # add --dry-run to list the URLs
virtualcell verify-data --data-dir datasets
virtualcell train --manifest datasets/manifest.json --run-dir runs/canonical
virtualcell evaluate --manifest datasets/manifest.json --run-dir runs/canonical --split both
virtualcell verify-results --run-dir runs/canonical
virtualcell rank runs/canonical/results/test_seed0/summary.json
```

Results are written to `runs/canonical/results/{validation,test}_seed0/summary.json`.
`verify-results` prints every metric next to the paper's value and fails if any
metric differs by more than 0.02.

Training never opens the H1 validation or test expression files. Their
perturbation lists tell the model which perturbations to predict. Only
`evaluate` opens the expression files, after training, to build and score
predicted cells.

To export one fitted prediction as a CSV file, with the calibration used in
scoring (mean absolute response 0.13 over the predicted perturbations):

```bash
virtualcell infer --run-dir runs/canonical --gene AASS --output AASS.csv
```

## Appendix experiments

[experiments/README.md](experiments/README.md) gives the commands for the
experiments added to the appendix: controlled baselines, component ablations,
source removals, network and sampling seeds, two further H1 splits, K562 as a
second target cell line, training-size draws and rescoring with statistics from
control cells only.

## Data

| Dataset | Cell line | Use |
|---|---|---|
| Arc Virtual Cell Challenge 2025 | H1 hESC | training responses and DE labels; validation and test scoring |
| Jiang et al. pathway screens | six cell lines, five conditions | external profile |
| Replogle et al. 2022 Perturb-seq | K562, RPE1 | external profile |
| KOLF2.1J Perturbation Cell Atlas | KOLF2.1J iPSC | KOLF profile |

No expression data are stored in this repository.
[docs/DATASETS.md](docs/DATASETS.md) gives the sources, file sizes, checksums
and preparation steps.

## Citation

```bibtex
@inproceedings{mukhtarov2027smallmodel,
  title     = {A Small-Model Approach to Zero-Shot Perturbation Response Prediction},
  author    = {Mukhtarov, Yusif and Sharipov, Aleksandr and Molybog, Igor},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). The datasets keep the
terms of their publishers.
