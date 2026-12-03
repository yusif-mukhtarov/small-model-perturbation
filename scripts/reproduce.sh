#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

python -m virtualcell download --data-dir datasets
python -m virtualcell run-all \
  --manifest datasets/manifest.json \
  --run-dir runs/canonical \
  --split both
python -m virtualcell verify-results --run-dir runs/canonical
