"""Offline evaluation for Task 1 (player identification) that mimics the test format.

Test format (notes/test_format.md): pool of 400 candidates x 100 black games; 400 questions,
100 each with 5/10/15/20 query games of the target player, also black; Top-5 list scored
e^{-(r-1)}. Test games are HD 0/1 only, so we keep black HD<=1 games.

Split: players with >= MIN_GAMES eligible games are shuffled with a fixed seed; the first
``N_FOLDS * POOL`` become held-out eval folds (never used to fit anything), the rest are
"train players" for learned metrics. In each fold every candidate is the target of exactly
one question -- this mirrors 400 questions vs 400 candidates but is an *assumption* about the
real test, so report scores with and without one-to-one re-ranking.
"""
from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FEAT_DIR = Path("data/features")
SPLIT_PATH = Path("data/splits/task1_eval.json")
POOL, CAND_GAMES, MAX_QUERY = 400, 100, 20
QUERY_SIZES = (5, 10, 15, 20)
MIN_GAMES = CAND_GAMES + MAX_QUERY
N_FOLDS = 2
SEED = 2026
RANK_WEIGHTS = np.exp(-np.arange(5))  # 1, .368, .135, .050, .018


@dataclass
class Games:
    """One row per (game, player); arrays aligned with ``meta``."""
    meta: pd.DataFrame  # player_id, game_id, rank (train only), hd, ...
    scal: np.ndarray  # float32 [N, n_scalars] (from common.features.SCALAR_NAMES)
    heat_all: np.ndarray  # uint8 [N, 361]
    heat_open: np.ndarray  # uint8 [N, 361]

    def take(self, idx) -> "Games":
        return Games(self.meta.iloc[idx].reset_index(drop=True), self.scal[idx],
                     self.heat_all[idx], self.heat_open[idx])


def _load_one(stem: Path, mask_fn=None) -> Games:
    from common.features import SCALAR_NAMES
    df = pd.read_parquet(stem.with_suffix(".parquet"))
    heat = np.load(stem.parent / f"{stem.name}_heat.npz")
    keep = np.ones(len(df), bool) if mask_fn is None else mask_fn(df)
    meta_cols = [c for c in ("player_id", "game_id", "rank", "color", "hd") if c in df.columns]
    meta_cols += [c for c in df.columns if c.startswith("open")]  # opening tokens (own moves)
    meta = df.loc[keep, meta_cols].reset_index(drop=True)
    seq_path = stem.parent / f"{stem.name}_seq.npz"
    if seq_path.exists():  # first moves of the game (common.moveseq), both colours
        z = np.load(seq_path)
        meta = pd.concat([meta, pd.DataFrame(z["seq"][keep], columns=[f"seq{i}" for i in range(z["seq"].shape[1])]),
                          pd.DataFrame(z["col"][keep], columns=[f"col{i}" for i in range(z["col"].shape[1])])], axis=1)
    return Games(meta,
                 df.loc[keep, SCALAR_NAMES].to_numpy(np.float32),
                 heat["heat_all"][keep], heat["heat_open"][keep])


def concat(parts: list[Games]) -> Games:
    return Games(pd.concat([p.meta for p in parts], ignore_index=True),
                 np.concatenate([p.scal for p in parts]),
                 np.concatenate([p.heat_all for p in parts]),
                 np.concatenate([p.heat_open for p in parts]))


def load_train_black() -> Games:
    """All black, HD<=1 training games (the test distribution)."""
    stems = sorted(Path(p).with_suffix("") for p in glob.glob(str(FEAT_DIR / "train_*.parquet")))
    return concat([_load_one(s, lambda d: (d.color == "B").to_numpy() & (d.hd <= 1).to_numpy())
                   for s in stems])


def load_test(split: str) -> tuple[Games, Games]:
    """-> (candidates, queries) for 'public' / 'private'; queries' player_id is the question_id."""
    d = FEAT_DIR / "task1"
    return _load_one(d / f"candidates_{split}"), _load_one(d / f"queries_{split}")


# ---------------------------------------------------------------- split

def make_split(g: Games, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    counts = g.meta.groupby("player_id").size()
    eligible = np.array(sorted(counts[counts >= MIN_GAMES].index))
    rng.shuffle(eligible)
    eval_players = eligible[: N_FOLDS * POOL]
    by_player = g.meta.groupby("player_id").game_id.apply(list)
    folds = []
    for f in range(N_FOLDS):
        players = eval_players[f * POOL:(f + 1) * POOL]
        sizes = rng.permutation(np.repeat(QUERY_SIZES, POOL // len(QUERY_SIZES)))
        cands, queries = {}, []
        for qi, (p, n) in enumerate(zip(players, sizes)):
            gids = rng.permutation(sorted(by_player[p]))
            cands[p] = list(gids[:CAND_GAMES])
            queries.append({"question_id": f"q_{qi:04d}", "player_id": p, "n": int(n),
                            "games": list(gids[CAND_GAMES:CAND_GAMES + n])})
        folds.append({"candidates": cands, "queries": queries})
    return {"seed": seed, "eval_players": list(eval_players), "folds": folds}


def get_split(g: Games) -> dict:
    if SPLIT_PATH.exists():
        return json.loads(SPLIT_PATH.read_text())
    s = make_split(g)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(s))
    return s


@dataclass
class Fold:
    cand: Games
    cand_owner: np.ndarray  # [n_cand_games] index into cand_ids
    cand_ids: list[str]
    query: Games
    query_owner: np.ndarray  # [n_query_games] index into question list
    question_ids: list[str]
    truth: np.ndarray  # [n_questions] index into cand_ids (-1 if unknown)
    sizes: np.ndarray  # [n_questions] number of query games


def build_fold(g: Games, fold: dict) -> Fold:
    key = pd.Series(np.arange(len(g.meta)), index=pd.MultiIndex.from_frame(g.meta[["player_id", "game_id"]]))
    cand_ids = list(fold["candidates"])
    ci = [(p, gid) for p in cand_ids for gid in fold["candidates"][p]]
    co = np.repeat(np.arange(len(cand_ids)), [len(fold["candidates"][p]) for p in cand_ids])
    qs = fold["queries"]
    qi = [(q["player_id"], gid) for q in qs for gid in q["games"]]
    qo = np.repeat(np.arange(len(qs)), [len(q["games"]) for q in qs])
    pos = {p: i for i, p in enumerate(cand_ids)}
    return Fold(g.take(key.loc[ci].to_numpy()), co, cand_ids, g.take(key.loc[qi].to_numpy()), qo,
                [q["question_id"] for q in qs], np.array([pos[q["player_id"]] for q in qs]),
                np.array([q["n"] for q in qs]))


def test_fold(split: str) -> Fold:
    cand, query = load_test(split)
    cand_ids = list(dict.fromkeys(cand.meta.player_id))
    qids = list(dict.fromkeys(query.meta.player_id))
    cpos = {p: i for i, p in enumerate(cand_ids)}
    qpos = {q: i for i, q in enumerate(qids)}
    qo = query.meta.player_id.map(qpos).to_numpy()
    return Fold(cand, cand.meta.player_id.map(cpos).to_numpy(), cand_ids, query, qo, qids,
                np.full(len(qids), -1), np.bincount(qo))


# ---------------------------------------------------------------- scoring

def top5(scores: np.ndarray) -> np.ndarray:
    """scores [n_questions, n_candidates] (higher = more likely) -> candidate indices [n_q, 5]."""
    return np.argsort(-scores, axis=1)[:, :5]


def score_top5(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-question competition score."""
    hit = pred == truth[:, None]
    return (hit * RANK_WEIGHTS).sum(1)


def report(scores: np.ndarray, fold: Fold) -> dict:
    s = score_top5(top5(scores), fold.truth)
    rank = (scores > scores[np.arange(len(fold.truth)), fold.truth][:, None]).sum(1)
    out = {"score": float(s.mean()), "top1": float((rank == 0).mean()), "top5": float((rank < 5).mean()),
           "mrr": float((1 / (rank + 1)).mean())}
    for n in QUERY_SIZES:
        out[f"score@{n}"] = float(s[fold.sizes == n].mean())
    return out
