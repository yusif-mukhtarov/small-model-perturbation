# Appendix experiments

These scripts produced the additional experiments in the paper's appendix. They
reuse the package for fitting and scoring, so every variant shares the DE
heads, the calibration, the cell construction and the evaluator of the main
model, and only the part under test changes.

Run the commands from the repository root after `virtualcell download` and one
full run on the official split:

```bash
virtualcell run-all --manifest datasets/manifest.json --run-dir runs/official --split both
```

Name that run directory `official`: `aggregate.py` computes the average rank
among the 26 published entries only for a directory with this name.

In the release check, one full run (profile extraction, every fit and the
scoring of both splits) took 30 minutes on 18 CPU cores with the real-data DE
tables already cached, in a container limited to 100 GB of memory; see
[docs/ENVIRONMENT.md](../docs/ENVIRONMENT.md). The scripts need no GPU.

Two shortcuts save time without changing any result:

- `external.npz` and `kolf_rows.npz` in a run's `cache/` depend only on the
  external datasets and the gene panel. Copy them from `runs/official/cache/`
  into a new run's `cache/` to skip profile extraction, 13 of the 30 minutes.
- The real-data DE tables in `cache/de_real/` depend only on the scored file.
  Link one shared directory into every run that scores the same file.

## Controlled baselines and component ablations

Each baseline replaces only the response predictor:

| Name | Response predictor |
|---|---|
| `b_mean` | mean H1 training response |
| `b_external` | external profile, used directly |
| `b_kolf` | KOLF profile, used directly |
| `b_ridge` | per-gene ridge regression alone |
| `b_transpert_style` | similarity-weighted average of H1 training responses, temperature chosen by out-of-fold Pearson on training perturbations |
| `b_linear` | linear model of Ahlmann-Eltze et al. (2025) |

The ablations remove one fitted component from the trained model without
refitting the others: `no_neural`, `no_krr` for the kernel ridge regression,
`no_hr` for the per-gene ridge regression and `no_mag` for the magnitude model.
The four components are fitted independently of each other, so removing one
without refitting the others gives the same model as retraining without it.
`canonical_recomputed` recomputes the full model and checks that `variants.py`
matches the fitted run.

```bash
V="b_mean b_external b_kolf b_ridge b_transpert_style b_linear canonical_recomputed no_neural no_krr no_hr no_mag"
VIRTUALCELL_RUN_DIR=runs/official VIRTUALCELL_MANIFEST=runs/official/resolved_manifest.json \
    python experiments/variants.py $V
for v in $V; do
    python experiments/score_variant.py runs/official datasets/manifest.json $v test
done
python experiments/aggregate.py agg_official.csv runs/official
```

`aggregate.py` reports each variant's metrics, its average rank and paired
Wilcoxon tests against the full model over the held-out perturbations.

## Network and sampling seeds

Two more three-network ensembles, with seeds 45 to 47 and 48 to 50:

```bash
for s in seeds_45_46_47 seeds_48_49_50; do
    VIRTUALCELL_RUN_DIR=runs/official VIRTUALCELL_MANIFEST=runs/official/resolved_manifest.json \
        python experiments/variants.py $s
    python experiments/score_variant.py runs/official datasets/manifest.json $s test
done
```

Rescoring the fitted model with response-sampling seeds 7, 99 and 2024; seed 0
is the canonical run:

```bash
for s in 7 99 2024; do
    python experiments/score_variant.py runs/official datasets/manifest.json canonical test $s
done
```

## Source removals

These retrain every component without one source profile:

```bash
for s in no_kolf no_external; do
    mkdir -p runs/src_$s/cache
    cp runs/official/cache/external.npz runs/official/cache/kolf_rows.npz runs/src_$s/cache/
    python experiments/ablate_source.py $s runs/src_$s
    virtualcell run-all --manifest datasets/manifest.json --run-dir runs/src_$s --split test
done
virtualcell rank runs/src_no_kolf/results/test_seed0/summary.json \
    runs/src_no_external/results/test_seed0/summary.json
```

Do not pass `--force-prepare` here: it would rebuild the removed profile.

## Further H1 splits, folds B and C

The 200 official training and validation perturbations are split into two
held-out sets of 100, balanced on cell count, with seed 2027. Each fold
trains on 150 of the remaining perturbations and calibrates on 50, like the
official split. Together with the official test split, every one of the 300
H1 perturbations is held out once.

```bash
python experiments/make_folds.py --raw-dir datasets/raw/arc \
    --manifest datasets/manifest.json --out datasets/folds
for f in B C; do
    virtualcell run-all --manifest datasets/folds/fold$f/manifest.json \
        --run-dir runs/fold$f --split test
    VIRTUALCELL_RUN_DIR=runs/fold$f VIRTUALCELL_MANIFEST=runs/fold$f/resolved_manifest.json \
        python experiments/variants.py b_mean b_external b_kolf b_ridge b_transpert_style b_linear
    for v in b_mean b_external b_kolf b_ridge b_transpert_style b_linear; do
        python experiments/score_variant.py runs/fold$f datasets/folds/fold$f/manifest.json $v test
    done
done
python experiments/pooled.py runs/official runs/foldB runs/foldC
```

`pooled.py` pools the held-out perturbations of all three splits and runs paired
Wilcoxon tests of the full model against each variant.

## Second target cell line: K562

The targets are the 268 Virtual Cell Challenge perturbations that the K562
genome-wide screen measures with at least 50 cells, split into three folds.
No source may contain K562 cells. The sources are therefore all 300 H1
perturbations, RPE1, and the Jiang screens with their K562 cells removed. The
K562 essential screen is excluded because it is the same cell line. All model
constants keep their H1 values.

`prep_k562_sources.py` writes the Jiang files without K562 cells and log1p
copies of the three H1 files, which enter as external sources. Keep the order
of `--external-local` below: profile rows are averaged in this order, and the
order affects results at floating-point precision.

```bash
S=datasets/processed/k562_sources
J=datasets/processed/jiang
python experiments/prep_k562_sources.py \
    --jiang $J/IFNG_Perturb_seq.h5ad $J/IFNB_Perturb_seq.h5ad $J/TNFA_Perturb_seq.h5ad \
            $J/INS_Perturb_seq.h5ad $J/TGFB_Perturb_seq.h5ad \
    --h1-raw datasets/raw/arc/adata_Training.h5ad datasets/raw/arc/adata_Validation.h5ad \
             datasets/raw/arc/adata_Test.h5ad \
    --out $S
python experiments/make_k562.py \
    --gwps datasets/raw/replogle/ReplogleWeissman2022_K562_gwps.h5ad \
    --vcc-targets datasets/processed/kolf/targets.txt \
    --base-manifest datasets/manifest.json \
    --kolf datasets/processed/kolf/kolf_rows.npz \
    --external-local $S/IFNG_Perturb_seq_noK562.h5ad $S/IFNB_Perturb_seq_noK562.h5ad \
                     $S/TNFA_Perturb_seq_noK562.h5ad $S/INS_Perturb_seq_noK562.h5ad \
                     $S/TGFB_Perturb_seq_noK562.h5ad $S/adata_Training_log1p.h5ad \
                     $S/adata_Validation_log1p.h5ad $S/adata_Test_log1p.h5ad \
    --external-count datasets/raw/replogle/ReplogleWeissman2022_rpe1.h5ad \
    --out datasets/k562
V="b_mean b_external b_kolf b_ridge b_transpert_style b_linear no_neural no_krr no_hr no_mag"
for f in 0 1 2; do
    virtualcell run-all --manifest datasets/k562/k562_fold$f/manifest.json \
        --run-dir runs/k562_fold$f --split test
    VIRTUALCELL_RUN_DIR=runs/k562_fold$f VIRTUALCELL_MANIFEST=runs/k562_fold$f/resolved_manifest.json \
        python experiments/variants.py $V
    for v in $V; do
        python experiments/score_variant.py runs/k562_fold$f datasets/k562/k562_fold$f/manifest.json $v test
    done
done
python experiments/pooled.py runs/k562_fold0 runs/k562_fold1 runs/k562_fold2
```

The external profile of K562 fold 0 can be copied into folds 1 and 2: the
three folds share their sources and gene panel.

## Training-size draws

Three random draws each of 25, 50 and 100 of the 150 official training
perturbations, keeping all training controls and the official validation and
test splits:

```bash
python experiments/make_size_draws.py --training datasets/raw/arc/adata_Training.h5ad \
    --manifest datasets/manifest.json --out datasets/sizes --sizes 25 50 100 --draws 3
for n in 25 50 100; do for d in 1 2 3; do
    virtualcell run-all --manifest datasets/sizes/n${n}_d$d/manifest.json \
        --run-dir runs/size_n${n}_d$d --split test
done; done
virtualcell rank runs/size_*/results/test_seed0/summary.json
```

## Statistics from control cells only

Construction uses two statistics of the scored file: the median library size
used for normalization and the clipping ceiling. By default both are computed
from all cells of the file. This rescoring computes both from the control
cells only:

```bash
R=runs/official
VIRTUALCELL_RUN_DIR=$R VIRTUALCELL_MANIFEST=$R/resolved_manifest.json \
python experiments/eval_controls_only.py \
    --delta $R/artifacts/delta_canonical.npz --split test \
    --real-data datasets/raw/arc/adata_Test.h5ad \
    --out-dir $R/results/controls_only_test_seed0 \
    --de-probability $R/artifacts/de_probability_kolf_kernel_final.npz \
    --de-count $R/artifacts/de_count_prediction.npz --response-seed 0
virtualcell rank $R/results/controls_only_test_seed0/summary.json
```

## Note on input storage

The fold, K562 and size-draw runs reported in the paper used training files
stored as log1p counts, converted from the raw counts that Arc distributes.
The loaders accept both forms, and `make_size_draws.py` keeps the storage of
its input. The two forms differ
only by floating-point rounding.
