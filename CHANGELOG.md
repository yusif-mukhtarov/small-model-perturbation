# Changelog

## 1.1.1, public release

The model, its constants and its random seeds are those of the code submitted
with the paper.

- `virtualcell download` fetches every public input, converts and rechunks the
  Jiang files, and checks sizes, checksums and the content of the KOLF2.1J rows.
- The training loaders accept the H1 training file as raw counts, as Arc
  distributes it, or as log1p counts.
- `virtualcell verify-results` prints every metric next to the paper's value,
  with an absolute tolerance of 0.02.
- `virtualcell rank` computes a run's average rank among the 26 published
  entries of the paper's Table 2.
- `virtualcell infer` exports a prediction with the calibration used in scoring.
- [experiments/](experiments/) holds the scripts of the appendix experiments.
- [docker/](docker/) holds the Python and R container definitions.
- Unit tests and a CI workflow.

## 1.0.0, 2026-07-31

Code and data supplement submitted with the paper for review.
