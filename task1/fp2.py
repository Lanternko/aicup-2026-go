"""Opening-fingerprint scores for the Task 1 added test set (few query games, 10 per candidate).

For a query game q and a candidate game c, L(q, c) = length of the common prefix of the player's
own first OPEN_TOKENS moves (``open0..open9``; optionally maximised over the 8 board symmetries).
M[q, cand] = max over that candidate's games. A log-likelihood ratio table LLR[M] (true candidate
vs others) is fitted on one fold and applied to the other; the question score is
    log_softmax(S_lda / tau) + w * sum_q LLR[M[q, cand]].

    python -m task1.fp2 eval
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import eval2 as V
from . import evalkit as E

CACHE = Path("data/results/task1v2_proj.npz")
K = 10
SIZE = 19


def tokens(g: E.Games, sym: int = 0) -> np.ndarray:
    T = g.meta[[f"open{i}" for i in range(K)]].to_numpy().astype(np.int32)
    if sym == 0:
        return T
    x, y = T % SIZE, T // SIZE
    if sym & 1:
        x = SIZE - 1 - x
    if sym & 2:
        y = SIZE - 1 - y
    if sym & 4:
        x, y = y, x
    return np.where(T < 0, -1, y * SIZE + x)


def prefix_len(Tq: np.ndarray, Tc: np.ndarray) -> np.ndarray:
    """-> uint8 [n_q, n_c] common-prefix length of the token rows."""
    out = np.zeros((len(Tq), len(Tc)), np.uint8)
    alive = np.ones((len(Tq), len(Tc)), bool)
    for k in range(Tq.shape[1]):
        alive &= (Tq[:, None, k] == Tc[None, :, k]) & (Tq[:, None, k] >= 0)
        out += alive
    return out


def match_matrix(f: E.Fold, syms=(0,), same_colour: bool = False) -> np.ndarray:
    """-> M [n_query_games, n_candidates] best prefix length against each candidate."""
    Tc = tokens(f.cand)
    L = np.zeros((len(f.query.meta), len(Tc)), np.uint8)
    for s in syms:
        L = np.maximum(L, prefix_len(tokens(f.query, s), Tc))
    if same_colour:
        L = L * (f.query.meta.color.to_numpy()[:, None] == f.cand.meta.color.to_numpy()[None, :])
    M = np.zeros((len(L), len(f.cand_ids)), np.uint8)
    np.maximum.at(M.T, f.cand_owner, L.T)
    return M


def llr_table(M: np.ndarray, f: E.Fold, alpha: float = 1.0) -> np.ndarray:
    true_c = f.truth[f.query_owner]
    pos = np.bincount(M[np.arange(len(M)), true_c], minlength=K + 1) + alpha
    allc = np.bincount(M.ravel(), minlength=K + 1).astype(float) - (pos - alpha) + alpha
    return np.log(pos / pos.sum()) - np.log(allc / allc.sum())


def fp_scores(M: np.ndarray, f: E.Fold, table: np.ndarray) -> np.ndarray:
    out = np.zeros((len(f.question_ids), M.shape[1]))
    np.add.at(out, f.query_owner, table[M])
    return out


def log_softmax(S, tau):
    L = S / tau
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def get_folds_and_proj():
    g = V.load_train()
    split = V.get_split(g)
    folds = [E.build_fold(g, f) for f in split["folds"]]
    if CACHE.exists():
        z = np.load(CACHE)
        proj = [(z[f"c{i}"], z[f"q{i}"]) for i in range(len(folds))]
    else:
        is_eval = g.meta.player_id.isin(set(split["eval_players"])).to_numpy()
        model = V.fit_lda(g.take(np.flatnonzero(~is_eval)))
        proj = [(model(f.cand), model(f.query)) for f in folds]
        np.savez(CACHE, **{f"c{i}": p[0] for i, p in enumerate(proj)}, **{f"q{i}": p[1] for i, p in enumerate(proj)})
    return folds, proj


def run_eval():
    folds, proj = get_folds_and_proj()
    S_lda = [V.scores(f, vc, vq, "mean") for f, (vc, vq) in zip(folds, proj)]
    variants = {"raw": dict(syms=(0,)), "sym8": dict(syms=range(8)),
                "raw_samecol": dict(syms=(0,), same_colour=True)}
    rows = []
    for name, kw in variants.items():
        Ms = [match_matrix(f, **kw) for f in folds]
        tabs = [llr_table(M, f) for M, f in zip(Ms, folds)]
        if name == "raw":
            print("LLR fold0", np.round(tabs[0], 2))
            tc = folds[0].truth[folds[0].query_owner]
            print("true-cand M dist", np.bincount(Ms[0][np.arange(len(tc)), tc], minlength=K + 1))
        for tau in (0.02, 0.05, 0.1):
            for w in (0, 0.25, 0.5, 1.0, 1.5):
                res = []
                for i, f in enumerate(folds):
                    S = log_softmax(S_lda[i], tau) + w * fp_scores(Ms[i], f, tabs[1 - i])
                    res.append(V.report(S, f))
                agg = {k: np.mean([r[k] for r in res]) for k in res[0]}
                rows.append({"fp": name, "tau": tau, "w": w, **agg, "f0": res[0]["score"], "f1": res[1]["score"]})
        # fingerprint alone
        res = [V.report(fp_scores(Ms[i], f, tabs[1 - i]) + 1e-6 * S_lda[i], f) for i, f in enumerate(folds)]
        rows.append({"fp": name + "_only", "tau": 0, "w": 1, **{k: np.mean([r[k] for r in res]) for k in res[0]}})
    df = pd.DataFrame(rows)
    df.to_csv("data/results/task1v2_fp_eval.csv", index=False)
    with pd.option_context("display.width", 220, "display.precision", 4, "display.max_rows", 200):
        print(df.sort_values("score", ascending=False).head(15))
        print(df[df.fp.str.endswith("_only")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval"])
    a = ap.parse_args()
    run_eval()
