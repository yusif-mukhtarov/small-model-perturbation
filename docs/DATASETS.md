# Data

`virtualcell download --data-dir datasets` downloads every input of the model,
prepares it and writes `datasets/manifest.json`, the only input the training
commands read. Nothing in this file needs to be done by hand unless a download
fails or R is missing.

## Sources

| ID | Dataset | Cell line | Use | Size |
|---|---|---|---|---:|
| `h1_training` | Arc Virtual Cell Challenge 2025, training split | H1 hESC | training responses and DE labels | 15.5 GB |
| `h1_validation` | Arc Virtual Cell Challenge 2025, validation split | H1 hESC | scoring only | 6.9 GB |
| `h1_test` | Arc Virtual Cell Challenge 2025, test split | H1 hESC | scoring only | 12.0 GB |
| `h1_validation_targets`, `h1_test_targets` | perturbation lists of both splits | H1 hESC | names of the perturbations to predict | 3 kB |
| `jiang_ifng`, `jiang_ifnb`, `jiang_tnfa`, `jiang_ins`, `jiang_tgfb` | Jiang et al., Systematic reconstruction of molecular pathway signatures | six cell lines under five conditions | external profile | 20.1 GB |
| `replogle_k562_gwps` | Replogle et al. 2022, genome-wide Perturb-seq | K562 | external profile | 8.8 GB |
| `replogle_k562_essential` | Replogle et al. 2022, essential-gene Perturb-seq | K562 | external profile | 1.5 GB |
| `replogle_rpe1` | Replogle et al. 2022, essential-gene Perturb-seq | RPE1 | external profile | 1.2 GB |
| KOLF rows | KOLF2.1J Perturbation Cell Atlas | KOLF2.1J iPSC | KOLF profile | 3 MB |

Records and direct URLs:

- Arc Virtual Cell Challenge: [dataset documentation](https://github.com/ArcInstitute/arc-virtual-cell-atlas/tree/main/virtual-cell-challenge).
- Jiang et al.: [Zenodo 14518762](https://doi.org/10.5281/zenodo.14518762).
- Replogle et al.: [Zenodo 10044268](https://doi.org/10.5281/zenodo.10044268).
- KOLF2.1J atlas: [project site](https://y-doctor.github.io/KOLF2.1J_Perturbation_Cell_Atlas).

[`resources/data_sources.json`](../src/virtualcell/resources/data_sources.json)
records the URL, expected size and, where the publisher provides one, the MD5
checksum of every file. `virtualcell download --dry-run` prints the URLs and
target paths without downloading. Interrupted downloads resume from their
`.part` files.

The KOLF2.1J atlas has no bulk download. The download step fetches only the 300
needed perturbation rows from the atlas site with HTTP range requests.

## H1 training file: raw counts

Arc's H1 training file stores raw UMI counts. The loaders detect the storage
and accept both raw and log1p counts. The validation and test files must store raw counts, and `evaluate`
stops with an error if they do not.

## Jiang conversion, the one step that needs R

The five Jiang files are Seurat objects. The download step converts them to
H5AD with [`convert_jiang.R`](../src/virtualcell/resources/convert_jiang.R),
which writes the log-normalized `logcounts` assay as `X`. The conversion needs
R 4.5 or newer with Seurat, SingleCellExperiment, rhdf5 and anndataR:

```r
install.packages(c("Seurat", "BiocManager"))
BiocManager::install(c("SingleCellExperiment", "rhdf5", "HDF5Array", "anndataR"))
```

Without a local R, use the R container. Run it after the downloads finish, then
run `virtualcell download` again to finish the remaining steps:

```bash
docker build -f docker/r.Dockerfile -t virtualcell-r .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/datasets:/work" virtualcell-r \
    raw/jiang processed/jiang
virtualcell download --data-dir datasets
```

`virtualcell download --no-convert` downloads and prepares everything except
the conversion, so the R container can run as soon as the downloads are
complete. Run `virtualcell download` once more afterwards: it rewrites the
converted files as described below.

anndataR stores each converted matrix as one HDF5 chunk of several gigabytes,
which makes every read decompress the whole matrix. The download step rewrites
such files with anndata's default chunking and checks that the content is
unchanged. This takes a few minutes per file and saves about 45 minutes per
file in profile extraction.

## ESM2 target vectors

The neural model reads an ESM2 embedding of each target gene's protein. The
package ships the 300 vectors this task needs
([`esm2_vcc300.pt`](../src/virtualcell/resources/esm2_vcc300.pt), 6 MB),
taken from the ESM2 feature file `ESM2_pert_features.pt` that the Virtual Cell
Challenge provided to participants.
[`esm2_metadata.json`](../src/virtualcell/resources/esm2_metadata.json) gives
the SHA-256 checksums of both files. The source file has no vector for `TAZ`,
so that vector is zero, as in the original training code.

## Disk use

| Content | Size |
|---|---:|
| Downloads | 66 GB |
| Converted Jiang files | 55 GB |
| Second copy of one converted file while it is rewritten | up to 16 GB |
| One run directory, including caches | under 5 GB |

About 125 GB in total, and about 140 GB while the largest converted file is
rewritten.

## Terms

Each dataset is subject to the terms of its publisher, given on the records
linked above. This repository stores no expression data.
