"""Fetch raw KOLF2.1J row chunks and materialize only declared perturbation rows."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://y-doctor.github.io/KOLF2.1J_Perturbation_Cell_Atlas"
META_URL = f"{BASE}/data/panel/all/meta.json?v=36"


def rng(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        payload = r.read()
    expected = end - start + 1
    if len(payload) == expected:
        return payload
    if len(payload) >= end + 1:
        return payload[start : end + 1]
    raise RuntimeError(f"short KOLF range: {len(payload)} != {expected}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", type=Path, required=True)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import scanpy as sc

    ad = sc.read_h5ad(a.h1, backed="r")
    panel = np.asarray(ad.var_names).astype(str)
    names = list(
        dict.fromkeys(
            [x.strip() for x in a.targets.read_text().splitlines() if x.strip()]
        )
    )
    with urllib.request.urlopen(META_URL, timeout=120) as r:
        meta = json.load(r)
    pi = {str(x): i for i, x in enumerate(meta["perts"])}
    gi = {str(x): i for i, x in enumerate(meta["genes"])}
    take = np.array([gi.get(x, -1) for x in panel], np.int64)
    keep = take >= 0
    effect = np.zeros((len(names), len(panel)), np.float32)
    mask = np.zeros(len(names), np.float32)
    chunk = int(meta["chunk_size"])
    row_bytes = int(meta["row_bytes"])
    scale = float(meta["scale"])
    for oi, g in enumerate(names):
        si = pi.get(g)
        if si is None:
            continue
        off = (si % chunk) * row_bytes
        ci = si // chunk
        row = np.frombuffer(
            rng(f"{BASE}/data/panel/all/chunk_{ci}.bin?v=36", off, off + row_bytes - 1),
            dtype=np.int8,
        )
        effect[oi, keep] = row[take[keep]].astype(np.float32) * scale
        mask[oi] = 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out,
        panel=panel,
        genes=np.asarray(names),
        E=effect,
        mask=mask,
        source_url=np.array(BASE),
    )
    print(f"saved {a.out}: {int(mask.sum())}/{len(names)} rows")


if __name__ == "__main__":
    main()
