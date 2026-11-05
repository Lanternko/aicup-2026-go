"""Hand-feature baseline for Task 2: per-game classifier + per-question aggregation.

    python -m task2.baseline eval [--n_train 400000]
    python -m task2.baseline predict

Per game: HistGradientBoosting on the 42 scalars + PCA of the opening / all-moves heat maps,
predicting p(rank | game). Per question (n games of one player): naive Bayes
``log P(r) = sum_i (log p_i(r) - log prior(r)) / T + log prior(r)`` with a temperature ``T`` that
undoes the independence assumption (tuned on the validation questions). Final rank maximises the
expected competition score (``evalkit.decide``).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier

from . import evalkit as E

OUT_DIR = Path("data/submissions")
PROBS_DIR = Path("data/task2_probs")
TEMPS = (1, 2, 3, 4, 6, 8, 12)


class Featurizer:
    def __init__(self, n_pca: int = 24):
        self.n_pca = n_pca

    @staticmethod
    def _norm(h):
        h = h.astype(np.float32)
        return np.sqrt(h / np.maximum(h.sum(1, keepdims=True), 1))

    def fit(self, g: E.Games, n: int = 100_000, seed: int = 0):
        idx = np.random.default_rng(seed).choice(len(g.meta), min(n, len(g.meta)), replace=False)
        self.p_open = PCA(self.n_pca, random_state=0).fit(self._norm(g.heat_open[idx]))
        self.p_all = PCA(self.n_pca, random_state=0).fit(self._norm(g.heat_all[idx]))
        return self

    def __call__(self, g: E.Games) -> np.ndarray:
        return np.hstack([g.scal, self.p_open.transform(self._norm(g.heat_open)),
                          self.p_all.transform(self._norm(g.heat_all))]).astype(np.float32)


def fit(g: E.Games, n_train: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(g.meta), min(n_train, len(g.meta)), replace=False)
    sub = g.take(idx)
    fz = Featurizer().fit(sub)
    y = sub.meta["rank"].map(E.RANK_IDX).to_numpy()
    t0 = time.time()
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                         l2_regularization=1.0, early_stopping=True,
                                         validation_fraction=0.05, n_iter_no_change=20, random_state=seed)
    clf.fit(fz(sub), y)
    print(f"HGB fit on {len(idx)} games: {clf.n_iter_} iters, {time.time() - t0:.0f}s")
    return fz, clf


def aggregate(logp: np.ndarray, owner: np.ndarray, n_q: int, T: float) -> np.ndarray:
    """Per-game log p(r|g) (uniform prior) -> per-question posterior [n_q, 10]."""
    L = np.zeros((n_q, logp.shape[1]))
    np.add.at(L, owner, logp)
    L = L / T
    L -= L.max(1, keepdims=True)
    P = np.exp(L)
    return P / P.sum(1, keepdims=True)


def run_eval(n_train: int):
    g = E.load_train()
    split = E.get_split(g)
    is_val = g.meta.player_id.isin(set(split["val_players"])).to_numpy()
    fz, clf = fit(g.take(np.flatnonzero(~is_val)), n_train)
    qs = split["questions"]
    rows, owner = E.question_rows(g, qs)
    q = g.take(rows)
    logp = np.log(np.clip(clf.predict_proba(fz(q)), 1e-6, 1))
    truth = np.array([E.RANK_IDX[x["rank"]] for x in qs])
    sizes = np.array([x["n"] for x in qs])
    cols = np.array([x["color"] for x in qs])
    gtruth = truth[owner]
    print(f"per-game: acc {np.mean(logp.argmax(1) == gtruth):.3f}, "
          f"score {E.score(E.decide(np.exp(logp)), gtruth).mean():.3f}")
    PROBS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(PROBS_DIR / "hgb_val.npz", logp=logp.astype(np.float32), owner=owner, truth=truth, sizes=sizes)
    for T in TEMPS:
        P = aggregate(logp, owner, len(qs), T)
        r = E.report(E.decide(P), truth, sizes, cols)
        r_arg = E.score(P.argmax(1), truth).mean()
        print(f"T={T:>2}: " + " ".join(f"{k} {v:.3f}" for k, v in r.items()) + f"  (argmax {r_arg:.3f})")


def run_predict(n_train: int, T: float):
    g = E.load_train()
    fz, clf = fit(g, n_train)
    out = []
    for split in ("public", "private"):
        q, qids, owner = E.load_test(split)
        logp = np.log(np.clip(clf.predict_proba(fz(q)), 1e-6, 1))
        np.savez(PROBS_DIR / f"hgb_{split}.npz", logp=logp.astype(np.float32), owner=owner)
        pred = E.decide(aggregate(logp, owner, len(qids), T))
        out += [(qid, E.RANKS[p]) for qid, p in zip(qids, pred)]
    sub = pd.DataFrame(out, columns=["question_id", "pred_rank"])
    validate(sub)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"task2_hgb_T{T:g}.csv"
    sub.to_csv(path, index=False)
    print(f"wrote {path}\n{sub.pred_rank.value_counts().reindex(E.RANKS).to_dict()}")


def validate(sub: pd.DataFrame):
    ref = pd.read_csv("data/test/task2/tests/sample_submission_rank.csv")
    assert list(sub.columns) == list(ref.columns), sub.columns
    assert sorted(sub.question_id) == sorted(ref.question_id)
    assert sub.pred_rank.isin(E.RANKS).all()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "predict"])
    ap.add_argument("--n_train", type=int, default=400_000)
    ap.add_argument("--T", type=float, default=4)
    a = ap.parse_args()
    run_eval(a.n_train) if a.cmd == "eval" else run_predict(a.n_train, a.T)
