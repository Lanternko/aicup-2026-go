"""Swap a cross-fitted feature file's validation/test rows for a full-data model's features.

The set model trains on cross-fitted features (fold-0 games scored by the fold-1 model and
vice versa). A model trained on all training players (e.g. kgft ``kfz``) only scores the
validation and test games; this writes a copy of a fold model's ``feat_*.npz`` whose rows
that the full model scored carry the full model's features, so ``setdata --pols`` can use it
unchanged.

    python -m task2.featswap data/runs/kfl0/feat_own.npz data/runs/kfz/feat_own.npz data/runs/kfzl0/feat_own.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def swap(base: str, full: str, out: str) -> None:
    b, f = np.load(base), np.load(full)
    rows, feat = b["rows"], b["feat"].copy()
    pos = {r: i for i, r in enumerate(rows)}
    hit = np.array([pos.get(r, -1) for r in f["rows"]])
    keep = hit >= 0
    feat[hit[keep]] = f["feat"][keep]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, rows=rows, feat=feat)
    print(f"{out}: {keep.sum()} of {len(rows)} rows from {full} ({(~keep).sum()} full-model rows not in base)")


if __name__ == "__main__":
    swap(*sys.argv[1:4])
