"""Extract features for the Task 1 test files: ``python -m task1.prep_test [--workers N]``.

Candidates are already one game per row. Query rows (``sgf_1..sgf_20``) are melted to one
game per row with ``player_id = question_id`` and ``game_id = <question_id>#<slot>``, so the
generic ``common.build_features`` pipeline can process them. Output goes to
``data/features/task1/{candidates,queries}_{public,private}.parquet`` (+ ``_heat.npz``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common.build_features import build

TEST_DIR = Path("data/test/task1/tests")
LONG_DIR = Path("data/test/task1/long")
OUT_DIR = Path("data/features/task1")


def melt_queries(split: str) -> Path:
    t = pd.read_csv(TEST_DIR / f"player_identification_test_{split}.csv")
    rows = []
    for _, r in t.iterrows():
        for i in range(1, int(r.num_games) + 1):
            rows.append((r.question_id, f"{r.question_id}#{i}", r[f"color_{i}"], r[f"sgf_{i}"]))
    df = pd.DataFrame(rows, columns=["player_id", "game_id", "color", "sgf_content"])
    assert df.sgf_content.notna().all()
    LONG_DIR.mkdir(parents=True, exist_ok=True)
    out = LONG_DIR / f"queries_{split}.csv"
    df.to_csv(out, index=False)
    return out


def cand_csv(split: str) -> Path:
    df = pd.read_csv(TEST_DIR / f"player_identification_candidates_{split}.csv")
    LONG_DIR.mkdir(parents=True, exist_ok=True)
    out = LONG_DIR / f"candidates_{split}.csv"
    df[["player_id", "game_id", "color", "sgf_content"]].to_csv(out, index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for split in ("public", "private"):
        for csv in (cand_csv(split), melt_queries(split)):
            n, sec = build(csv, OUT_DIR, workers=a.workers)
            print(f"{csv.name}: {n} games in {sec:.1f}s")
