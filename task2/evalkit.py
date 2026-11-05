"""Offline evaluation for Task 2 (rank prediction) that mimics the test format.

Test format (notes/test_format.md): 400 questions per split, 100 each with 5/10/15/20 games of one
player, all of one colour (B or W, about half each); games are HD 0/1 only. Score: 1 for the exact
rank, 1/e for an adjacent rank, else 0.

Split: players are split by a fixed seed into train (80%) and validation (20%); every game of a
validation player is held out. From validation players we draw ``N_PER_RANK`` questions per rank
(sizes and colours balanced), each from a single player and colour with enough HD<=1 games. A player
is reused only when a rank runs out of fresh players. Saved to ``data/splits/task2_eval.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from task1.evalkit import FEAT_DIR, Games, _load_one, concat  # noqa: F401  (shared loader)

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
RANK_IDX = {r: i for i, r in enumerate(RANKS)}
SPLIT_PATH = Path("data/splits/task2_eval.json")
QUERY_SIZES = (5, 10, 15, 20)
N_PER_RANK = 400
VAL_FRAC = 0.2
SEED = 2026


def load_train(hd_max: int = 1) -> Games:
    """All training games (both colours) with HD <= hd_max; meta has player_id, game_id, rank, color, hd."""
    stems = [FEAT_DIR / f"train_{r}" for r in RANKS]
    return concat([_load_one(s, lambda d: (d.hd <= hd_max).to_numpy()) for s in stems])


def make_split(g: Games, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    players = g.meta.groupby("player_id")["rank"].first()
    val = set()
    for r in RANKS:
        ps = np.array(sorted(players[players == r].index))
        rng.shuffle(ps)
        val |= set(ps[: int(round(len(ps) * VAL_FRAC))])
    m = g.meta[g.meta.player_id.isin(val)]
    by = m.groupby(["player_id", "color"]).game_id.apply(lambda s: sorted(s))
    questions = []
    for r in RANKS:
        sizes = np.tile(QUERY_SIZES, N_PER_RANK // len(QUERY_SIZES))
        colours = rng.permutation(np.repeat(["B", "W"], N_PER_RANK // 2))
        used: set = set()
        for n, c in zip(sizes, colours):
            pool = [p for (p, cc), gl in by.items() if cc == c and players[p] == r and len(gl) >= n]
            fresh = [p for p in pool if (p, c) not in used] or pool
            p = fresh[rng.integers(len(fresh))]
            used.add((p, c))
            games = list(rng.choice(by[(p, c)], n, replace=False))
            questions.append({"question_id": f"q_{len(questions):05d}", "player_id": p, "rank": r,
                              "color": c, "n": int(n), "games": games})
    return {"seed": seed, "val_players": sorted(val), "questions": questions}


def get_split(g: Games) -> dict:
    if SPLIT_PATH.exists():
        return json.loads(SPLIT_PATH.read_text())
    s = make_split(g)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(s))
    return s


def question_rows(g: Games, questions: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """-> (row indices into g, owner question index) for every query game."""
    key = pd.Series(np.arange(len(g.meta)), index=pd.MultiIndex.from_frame(g.meta[["player_id", "game_id"]]))
    rows = key.loc[[(q["player_id"], x) for q in questions for x in q["games"]]].to_numpy()
    owner = np.repeat(np.arange(len(questions)), [q["n"] for q in questions])
    return rows, owner


def load_test(split: str) -> tuple[Games, list[str], np.ndarray]:
    """-> (games, question ids, owner index per game) for 'public' / 'private'."""
    g = _load_one(FEAT_DIR / "task2" / f"queries_{split}")
    qids = list(dict.fromkeys(g.meta.player_id))
    pos = {q: i for i, q in enumerate(qids)}
    return g, qids, g.meta.player_id.map(pos).to_numpy()


# ---------------------------------------------------------------- scoring

ADJ = np.exp(-1)


def expected_score(P: np.ndarray) -> np.ndarray:
    """P [n, 10] rank probabilities -> expected competition score of predicting each rank."""
    E = P.copy()
    E[:, 1:] += ADJ * P[:, :-1]
    E[:, :-1] += ADJ * P[:, 1:]
    return E


def decide(P: np.ndarray) -> np.ndarray:
    return expected_score(P).argmax(1)


def score(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    d = np.abs(pred - truth)
    return np.where(d == 0, 1.0, np.where(d == 1, ADJ, 0.0))


def report(pred: np.ndarray, truth: np.ndarray, sizes: np.ndarray, colours: np.ndarray | None = None) -> dict:
    s = score(pred, truth)
    out = {"score": float(s.mean()), "exact": float((pred == truth).mean()),
           "within1": float((np.abs(pred - truth) <= 1).mean())}
    for n in QUERY_SIZES:
        out[f"@{n}"] = float(s[sizes == n].mean())
    if colours is not None:
        for c in ("B", "W"):
            out[c] = float(s[colours == c].mean())
    return out
