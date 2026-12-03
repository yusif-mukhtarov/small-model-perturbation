"""Canonical evaluation with the median library size and the clipping ceiling U
computed from control cells only (no perturbed test cell enters either statistic).

Usage: the arguments of virtualcell.core.evaluation, run with
VIRTUALCELL_RUN_DIR=RUN and VIRTUALCELL_MANIFEST=RUN/resolved_manifest.json
set in the environment. See experiments/README.md for the full command.
"""

import numpy as np
import virtualcell.core.evaluation as ev

_build = ev.build_pred


def control_median(adata, chunk_size=2048):
    rows = np.flatnonzero(adata.obs["target_gene"].astype(str).values == "non-targeting")
    totals = []
    for s in range(0, len(rows), chunk_size):
        block = adata.X[rows[s:s + chunk_size]]
        totals.append(np.asarray(block.sum(1)).ravel())
    t = np.concatenate(totals)
    m = float(np.median(t[t > 0]))
    print(f"[controls-only] median from {len(rows)} control cells = {m:.3f}", flush=True)
    return m


def build_from_controls(areal, delta, clip_max, *args, **kwargs):
    c = areal.obs["target_gene"].astype(str).values == "non-targeting"
    x = areal.X[np.flatnonzero(c)]
    u = float(x.max()) + max(1.0, 10.0 * 0.13)
    print(f"[controls-only] U {clip_max:.4f} (all cells) -> {u:.4f} (controls)", flush=True)
    return _build(areal, delta, u, *args, **kwargs)


ev.raw_median_total = control_median
ev.build_pred = build_from_controls
ev.main()
