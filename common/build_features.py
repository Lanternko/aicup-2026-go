"""Extract features for every game of a CSV: ``python -m common.build_features <csv> <out_dir> [--limit N]``.

Writes ``<out_dir>/<stem>.parquet`` (ids, rank if present, scalar features, opening tokens)
and ``<out_dir>/<stem>_heat.npz`` (heat_all, heat_open as uint8 [N, 361]).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as F


def _work(args):
    sgfs, colors = args
    out = [F.extract(s, c) for s, c in zip(sgfs, colors)]
    return (
        np.stack([o[0] for o in out]),
        np.stack([o[1] for o in out]),
        np.stack([o[2] for o in out]),
        np.stack([o[3] for o in out]),
    )


def build(csv: Path, out_dir: Path, limit: int | None = None, workers: int = 1, chunk: int = 500):
    df = pd.read_csv(csv, dtype={"player_id": str, "game_id": str}, nrows=limit)
    jobs = [
        (df.sgf_content.values[i:i + chunk], df.color.values[i:i + chunk])
        for i in range(0, len(df), chunk)
    ]
    t0 = time.time()
    if workers <= 1:
        parts = [_work(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_work, jobs)
    scal = np.concatenate([p[0] for p in parts])
    heat_all = np.concatenate([p[1] for p in parts])
    heat_open = np.concatenate([p[2] for p in parts])
    opening = np.concatenate([p[3] for p in parts])

    meta_cols = [c for c in ("player_id", "game_id", "rank", "color") if c in df.columns]
    out = df[meta_cols].reset_index(drop=True)
    out = pd.concat([out, pd.DataFrame(scal, columns=F.SCALAR_NAMES),
                     pd.DataFrame(opening, columns=[f"open{i}" for i in range(F.OPEN_TOKENS)])], axis=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / f"{csv.stem}.parquet")
    np.savez_compressed(out_dir / f"{csv.stem}_heat.npz", heat_all=heat_all, heat_open=heat_open)
    return len(df), time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    n, sec = build(a.csv, a.out_dir, a.limit, a.workers)
    print(f"{n} games in {sec:.1f}s ({n / sec:.0f} games/s)")
