"""Offline evaluation + prediction for the Task 1 *added* test set (pub2_/priv2_).

New format (README_player_identification_v2.md): per split 600 candidates x 10 games and 400
questions with 1/2/3/5 query games; both colours mixed (``color`` = the player's own colour);
the same player may answer several questions and some candidates answer none.

    python -m task1.eval2 eval      # offline table on held-out players
    python -m task1.eval2 predict --out NAME   # data/submissions/task1v2_<NAME>.csv (800 rows)

Split: players with >= MIN_GAMES HD<=1 games (any colour), shuffled with a fixed seed; the first
N_FOLDS*POOL are held out from LDA fitting. In each fold 400 of the 600 pool players are targets
(one question each, distinct -- an assumption), query games are disjoint from candidate games.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import evalkit as E
from .baseline import LDA, Featurizer

SPLIT_PATH = Path("data/splits/task1_eval2.json")
POOL, N_Q, CAND_GAMES = 600, 400, 10
QUERY_SIZES = (1, 2, 3, 5)
MIN_GAMES = CAND_GAMES + max(QUERY_SIZES)
N_FOLDS, SEED = 2, 2027
LDA_CAP = 60  # games per training player used to fit the LDA


def load_train() -> E.Games:
    stems = sorted(Path(p).with_suffix("") for p in glob.glob(str(E.FEAT_DIR / "train_*.parquet")))
    return E.concat([E._load_one(s, lambda d: (d.hd <= 1).to_numpy()) for s in stems])


def make_split(g: E.Games, seed: int = SEED, n_folds: int = N_FOLDS) -> dict:
    rng = np.random.default_rng(seed)
    counts = g.meta.groupby("player_id").size()
    eligible = np.array(sorted(counts[counts >= MIN_GAMES].index))
    rng.shuffle(eligible)
    eval_players = eligible[: n_folds * POOL]
    by_player = g.meta.groupby("player_id").game_id.apply(list)
    folds = []
    for f in range(n_folds):
        players = eval_players[f * POOL:(f + 1) * POOL]
        targets = rng.choice(len(players), N_Q, replace=False)
        sizes = rng.permutation(np.repeat(QUERY_SIZES, N_Q // len(QUERY_SIZES)))
        cands, queries, qn = {}, [], dict(zip(targets.tolist(), sizes.tolist()))
        for i, p in enumerate(players):
            gids = rng.permutation(sorted(by_player[p]))
            cands[p] = list(gids[:CAND_GAMES])
            if i in qn:
                n = qn[i]
                queries.append({"question_id": f"q_{len(queries):04d}", "player_id": p, "n": int(n),
                                "games": list(gids[CAND_GAMES:CAND_GAMES + n])})
        folds.append({"candidates": cands, "queries": queries})
    return {"seed": seed, "eval_players": list(eval_players), "folds": folds}


def get_split(g: E.Games) -> dict:
    if SPLIT_PATH.exists():
        return json.loads(SPLIT_PATH.read_text())
    s = make_split(g)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(s))
    return s


def fit_lda(train: E.Games, n_pca=256, n_out=128, cap=LDA_CAP, seed=0):
    feat = Featurizer().fit(train)
    rng = np.random.default_rng(seed)
    m = train.meta.assign(r=rng.random(len(train.meta)))
    m["k"] = m.groupby("player_id").r.rank(method="first")
    cnt = m.player_id.map(m.player_id.value_counts())
    keep = np.flatnonzero((m.k <= cap).to_numpy() & (cnt >= 10).to_numpy())
    sub = train.take(keep)
    lda = LDA(n_pca, n_out).fit(feat(sub), sub.meta.player_id.to_numpy())
    return lambda g: lda(feat(g))


# ---------------------------------------------------------------- scoring

def _norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def _means(V, owner, n):
    out = np.zeros((n, V.shape[1]))
    np.add.at(out, owner, V)
    return out / np.maximum(np.bincount(owner, minlength=n), 1)[:, None]


def colour_center(V: np.ndarray, is_black: np.ndarray, ref_V: np.ndarray, ref_black: np.ndarray):
    """Subtract the per-colour mean (estimated on the candidate pool) from each game vector."""
    out = V.astype(np.float64).copy()
    for b in (True, False):
        out[is_black == b] -= ref_V[ref_black == b].mean(0)
    return out


def scores(fold: E.Fold, Vc, Vq, method: str) -> np.ndarray:
    cb = fold.cand.meta.color.to_numpy() == "B"
    qb = fold.query.meta.color.to_numpy() == "B"
    nc, nq = len(fold.cand_ids), len(fold.question_ids)
    if method.endswith("_cc"):
        Vc, Vq = colour_center(Vc, cb, Vc, cb), colour_center(Vq, qb, Vc, cb)
        base = method[:-3]
    else:
        mu = Vc.mean(0)
        Vc, Vq = Vc - mu, Vq - mu
        base = method
    if base == "mean":
        C = _norm(_means(Vc, fold.cand_owner, nc))
        Q = _norm(_means(Vq, fold.query_owner, nq))
        return Q @ C.T
    if base == "game":  # mean pairwise cosine of single games
        G = _norm(Vq) @ _norm(Vc).T  # [n_qgames, n_cgames]
        Gc = np.zeros((len(Vq), nc))
        np.add.at(Gc.T, fold.cand_owner, G.T)
        Gc /= np.bincount(fold.cand_owner, minlength=nc)[None, :]
        return _means(Gc, fold.query_owner, nq)
    if base == "nqc":  # normalised query mean vs normalised-game candidate mean
        C = _norm(_means(_norm(Vc), fold.cand_owner, nc))
        Q = _norm(_means(_norm(Vq), fold.query_owner, nq))
        return Q @ C.T
    raise ValueError(method)


def col_softmax(S: np.ndarray, tau: float) -> np.ndarray:
    """Row log-softmax + lambda * column log-softmax (dual softmax)."""
    L = S / tau
    a = L - L.max(1, keepdims=True)
    b = L - L.max(0, keepdims=True)
    return (a - np.log(np.exp(a).sum(1, keepdims=True))) + (b - np.log(np.exp(b).sum(0, keepdims=True)))


def report(S, fold):
    s = E.score_top5(E.top5(S), fold.truth)
    rank = (S > S[np.arange(len(fold.truth)), fold.truth][:, None]).sum(1)
    out = {"score": float(s.mean()), "top1": float((rank == 0).mean()), "top5": float((rank < 5).mean())}
    for n in QUERY_SIZES:
        out[f"@{n}"] = float(s[fold.sizes == n].mean())
    return out


METHODS = ["mean", "mean_cc", "game", "game_cc", "nqc", "nqc_cc"]
TAUS = (None, 0.02, 0.05, 0.1)


def run_eval(methods=METHODS, n_pca=256, n_out=128):
    g = load_train()
    split = get_split(g)
    is_eval = g.meta.player_id.isin(set(split["eval_players"])).to_numpy()
    train = g.take(np.flatnonzero(~is_eval))
    folds = [E.build_fold(g, f) for f in split["folds"]]
    print(f"train players {train.meta.player_id.nunique()} games {len(train.meta)}", flush=True)
    model = fit_lda(train, n_pca, n_out)
    del train
    proj = [(model(f.cand), model(f.query)) for f in folds]
    rows = []
    for m in methods:
        Ss = [scores(f, vc, vq, m) for f, (vc, vq) in zip(folds, proj)]
        for t in TAUS:
            res = [report(S if t is None else col_softmax(S, t), f) for S, f in zip(Ss, folds)]
            agg = {k: np.mean([r[k] for r in res]) for k in res[0]}
            rows.append({"method": m, "tau": t or 0, **agg})
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    df = pd.DataFrame(rows)
    Path("data/results").mkdir(parents=True, exist_ok=True)
    df.to_csv(f"data/results/task1v2_eval_p{n_pca}_o{n_out}.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(df.sort_values("score", ascending=False).head(10))


def test_fold2(split: str) -> E.Fold:
    d = E.FEAT_DIR / "task1"
    cand, query = E._load_one(d / f"candidates2_{split}"), E._load_one(d / f"queries2_{split}")
    cand_ids = list(dict.fromkeys(cand.meta.player_id))
    qids = list(dict.fromkeys(query.meta.player_id))
    cpos = {p: i for i, p in enumerate(cand_ids)}
    qpos = {q: i for i, q in enumerate(qids)}
    qo = query.meta.player_id.map(qpos).to_numpy()
    return E.Fold(cand, cand.meta.player_id.map(cpos).to_numpy(), cand_ids, query, qo, qids,
                  np.full(len(qids), -1), np.bincount(qo))


def run_predict(method: str, tau: float | None, out: str, n_pca=256, n_out=128):
    g = load_train()
    model = fit_lda(g, n_pca, n_out)
    rows = []
    for split in ("public", "private"):
        f = test_fold2(split)
        S = scores(f, model(f.cand), model(f.query), method)
        np.save(f"data/results/task1v2_S_{out}_{split}.npy", S)
        if tau:
            S = col_softmax(S, tau)
        top = E.top5(S)
        print(split, "distinct top-1", len(set(top[:, 0])), "of", len(top))
        for q, t in zip(f.question_ids, top):
            rows.append([q] + [f.cand_ids[i] for i in t])
    sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
    p = Path(f"data/submissions/task1v2_{out}.csv")
    sub.to_csv(p, index=False)
    print("wrote", p, len(sub))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "predict"])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--method", default="mean_cc")
    ap.add_argument("--tau", type=float)
    ap.add_argument("--out", default="lda")
    ap.add_argument("--n_pca", type=int, default=256)
    ap.add_argument("--n_out", type=int, default=128)
    a = ap.parse_args()
    if a.cmd == "eval":
        run_eval(a.methods, a.n_pca, a.n_out)
    else:
        run_predict(a.method, a.tau, a.out, a.n_pca, a.n_out)
