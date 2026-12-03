# Environment

## Software

- Python 3.12. [`requirements.txt`](../requirements.txt) pins the direct
  dependencies to the versions of every reported run, including
  `cell-eval==0.7.2`, the evaluator of the paper, and `pdex==0.2.2`, which
  computes the DE labels.
- R 4.5 or newer with Seurat, SingleCellExperiment, rhdf5 and anndataR, for
  the one-time Jiang conversion only.
- Linux. The code has not been tested on macOS or Windows.

The model trains on the CPU by default. If a CUDA build of PyTorch finds a GPU,
the neural model trains on it. Neural training is not bit-identical across
hardware; [REPRODUCTION.md](REPRODUCTION.md) shows the size of the difference.

## Containers

```bash
docker build -f docker/python.Dockerfile -t virtualcell .
docker build -f docker/r.Dockerfile -t virtualcell-r .
```

The Python image installs the pinned requirements and the package, and sets
`PYTHONHASHSEED=0`. The manifest and the run directory store absolute paths,
so download and train in the same place: both on the host, or both in the
container with the same mount. In the container:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" virtualcell \
    virtualcell download --data-dir datasets
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" virtualcell \
    virtualcell run-all --manifest datasets/manifest.json --run-dir runs/canonical
```

The download stops at the Jiang conversion because the image has no R. Run the
R container described in [DATASETS.md](DATASETS.md), then repeat the download
command.

## Hardware of the recorded runs

| Run | Hardware |
|---|---|
| Paper | NVIDIA A10 GPU for the neural model |
| Refactor parity check, July 2026 | 18 logical CPUs of an AMD EPYC 74F3, 216 GiB memory, Ubuntu 24.04 |
| Rebuild from public data, October 2026 | NVIDIA DGX Spark, 20-core ARM CPU, 121 GiB memory, Docker |
| Release check, 2 December 2026 | NVIDIA DGX Spark, Docker container limited to 18 CPUs and 100 GB of memory, no GPU |

## Time, memory and disk

Measured in the release check of 2 December 2026 (container limited to 18
CPUs and 100 GB of memory). The real-data DE tables of both splits came from an
earlier run's `cache/de_real/`; the first scoring of a file also computes that
table and takes longer.

| Step | Time |
|---|---:|
| Profile extraction from the eight source files | 13 min |
| DE labels of the 150 training perturbations | 5 min |
| Training cache, DE heads, direct and neural models | 2 min |
| Scoring the validation split, 98,927 cells | 3 min |
| Scoring the test split, 170,846 cells | 6 min |
| `run-all`, all of the above | 30 min |

The container's memory limit was 100 GB, and the recorded peak of `run-all`,
file cache included, was 98 GB. The R conversion of the smallest Jiang object
(TGF-beta, 2.6 GB) took 80 seconds with a recorded peak of 42 GB, file cache
included; the larger objects need more. Rewriting that converted file with
smaller HDF5 chunks took 19 seconds. A finished run directory holds 1.1 GB,
of which the caches are 0.6 GB. [DATASETS.md](DATASETS.md) gives the disk use
of the data.
