# Reproduction record

This file records every end-to-end run of the model whose numbers appear in the
paper or in this repository. All runs use response seed 0 and the complete
validation and test splits.

Metric names follow `summary.json`:

| Key | Paper name |
|---|---|
| `overlap_at_N` | DES |
| `discrimination_score_l1` | PDS |
| `mae` | MAE |
| `de_spearman_sig` | DEG Spearman |
| `de_spearman_lfc_sig` | LFC Spearman |
| `pr_auc` | AUPRC |
| `pearson_delta` | Pearson delta |
| `vcc` | composite |

## 1. Paper results

The values in the paper come from the original research pipeline, trained on an
NVIDIA A10 GPU. They are stored in
[`reference_metrics.json`](../src/virtualcell/resources/reference_metrics.json),
which `virtualcell verify-results` compares against.

| Split | DES | PDS | MAE | DEG | LFC | AUPRC | Pearson | Composite | Average rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.2394 | 0.7556 | 0.0774 | 0.6610 | 0.4616 | 0.2652 | 0.2825 | 0.2154 | |
| Test | 0.2295 | 0.7522 | 0.0814 | 0.6110 | 0.4446 | 0.2465 | 0.2556 | 0.2094 | 8.43 |

## 2. Refactor parity check, July 2026

Version 1.0.0 of this package is a refactor of the research pipeline. On
2026-07-28 it was rebuilt from the authors' copies of the input files, in which
the H1 training matrix was stored as log1p counts, on 18 cores of an AMD EPYC
74F3 CPU. It matched the paper's values within `3.9e-07` on validation and
`6.3e-09` on test. Further checks on the same inputs:

- The regenerated external profile, 14,525 rows, was byte-for-byte identical to
  the original.
- All 300 KOLF rows were equal after alignment by perturbation name.
- Every H1 response, ESM2 vector, mask, held-out index and DE label used in
  fitting was equal.
- The direct model and the predicted magnitudes were equal.
- Retraining the networks on the CPU changed responses by at most `2.2e-07`.

## 3. Rebuild from public data, October 2026

The model was rebuilt from a fresh download of every public input on a DGX
Spark, using its 20-core ARM CPU. The H1 training file was converted from raw
to log1p counts before training, and the Jiang files were converted from Seurat
and rewritten with smaller HDF5 chunks. The package does this preparation
itself and reads the raw counts directly.

| Split | DES | PDS | MAE | DEG | LFC | AUPRC | Pearson | Composite | Average rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.2366 | 0.7540 | 0.0768 | 0.6587 | 0.4616 | 0.2668 | 0.2819 | 0.2133 | |
| Test | 0.2302 | 0.7547 | 0.0814 | 0.6250 | 0.4456 | 0.2466 | 0.2570 | 0.2114 | 8.43 |

The largest difference from the paper is 0.014, in test DEG Spearman. The
average rank is unchanged. `verify-results` uses an absolute tolerance of 0.02.

## 4. Release checks of versions 1.1.0 and 1.1.1, December 2026

On 2026-12-02, version 1.1.0 was installed from this repository into the
Docker image of the October rebuild, which holds the pinned packages, and run
end to end with `download`, `run-all` and `verify-results` on a DGX Spark. The
container had 18 CPUs, 100 GB of memory and no GPU. The unit tests passed. The
downloads were the files of the October rebuild, verified again by size and,
where the publisher gives one, MD5 checksum. The KOLF rows were fetched again
and were identical to October's. The five converted Jiang files were those of
the October rebuild. The release's `convert_jiang.R` was run on the TGF-beta
object in the R container; after rechunking, its output matched the October
file in every matrix entry, every gene and cell name, and the guide, gene and
cell-type annotations. The H1 training file was read as raw counts, as Arc
distributes it. Scoring read the real-data DE tables cached by the October
rebuild.

| Split | DES | PDS | MAE | DEG | LFC | AUPRC | Pearson | Composite | Average rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.2375 | 0.7544 | 0.0768 | 0.6587 | 0.4610 | 0.2667 | 0.2819 | 0.2139 | |
| Test | 0.2308 | 0.7547 | 0.0814 | 0.6241 | 0.4443 | 0.2467 | 0.2571 | 0.2116 | 8.43 |

`verify-results` passed. The largest difference from the paper is 0.013, again
in test DEG Spearman, and the average rank is 8.43 with the same seven
per-metric ranks as the paper (24, 9, 2, 3, 1, 18, 2). Compared with the
October rebuild, every metric differs by at most 0.0013 (test LFC Spearman).
The external profile and the KOLF rows are identical. The H1 training
responses differ by at most `1.9e-06`; the October rebuild read a log1p copy
of the training file, and the release check read the raw counts.
[ENVIRONMENT.md](ENVIRONMENT.md) records the time and memory of each step.

On 2026-12-03, version 1.1.1 was checked the same way on the same machine,
with the same container limits and the same data, in a new run directory. The
unit tests, `verify-data` and `verify-results` passed. This time scoring
computed the real-data DE tables itself, and `run-all` took 35 minutes. Every
metric of both splits and every fitted array were identical to those of the
1.1.0 check. The run used the KOLF rows fetched on 2 December.
