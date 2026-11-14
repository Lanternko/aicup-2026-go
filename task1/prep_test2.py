"""Extract features for the Task 1 *added* test set (v2, prefixes pub2_/priv2_).

    python -m task1.prep_test2 [--workers N]

Same as ``task1.prep_test`` but reads ``player_identification_{test2,candidates2}_{split}.csv``
from the v2 package and writes ``data/features/task1/{candidates2,queries2}_{split}``.
Query and candidate games mix black and white; ``color`` is the player's own colour.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common.build_features import build

TEST_DIR = Path("data/test/task1/v2/tests")
LONG_DIR = Path("data/test/task1/long")
OUT_DIR = Path("data/features/task1")


def melt_queries(split: str) -> Path:
    t = pd.read_csv(TEST_DIR / f"player_identification_test2_{split}.csv", keep_default_na=False)
    rows = []
    for _, r in t.iterrows():
        for i in range(1, int(r.num_games) + 1):
            assert r[f"color_{i}"] in ("B", "W") and r[f"sgf_{i}"]
            rows.append((r.question_id, f"{r.question_id}#{i}", r[f"color_{i}"], r[f"sgf_{i}"]))
    df = pd.DataFrame(rows, columns=["player_id", "game_id", "color", "sgf_content"])
    LONG_DIR.mkdir(parents=True, exist_ok=True)
    out = LONG_DIR / f"queries2_{split}.csv"
    df.to_csv(out, index=False)
    return out


def cand_csv(split: str) -> Path:
    df = pd.read_csv(TEST_DIR / f"player_identification_candidates2_{split}.csv")
    LONG_DIR.mkdir(parents=True, exist_ok=True)
    out = LONG_DIR / f"candidates2_{split}.csv"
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
