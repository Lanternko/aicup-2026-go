"""Task 1 baseline: hand-crafted per-game vectors, mean per player, cosine retrieval.

    python -m task1.baseline eval                # offline table on the held-out folds
    python -m task1.baseline predict [--tau T] [--assign]  # writes data/submissions/task1_<name>*.csv

Game vector = [z-scored scalars | opening heat-map (first 20 own moves) | sqrt of the
normalised all-moves heat-map], each block scaled by a weight. Methods:
  raw  cosine on the centred mean vectors;
  lda  PCA + LDA fitted on train players (within-player whitening), then the same cosine.
``--tau`` applies a dual softmax over the question x candidate matrix and ``--assign`` puts the
Hungarian one-to-one match at rank 1; both help only if each candidate is the answer to exactly
one question (assumed, not confirmed, for the test).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from . import evalkit as E

OUT_DIR = Path("data/submissions")


# ---------------------------------------------------------------- game vectors

class Featurizer:
    def __init__(self, w_scal=1.0, w_open=1.0, w_all=1.0):
        self.w = (w_scal, w_open, w_all)

    def fit(self, g: E.Games) -> "Featurizer":
        s = self._log(g.scal)
        self.mu, self.sd = s.mean(0), s.std(0) + 1e-6
        return self

    @staticmethod
    def _log(s):
        return np.sign(s) * np.log1p(np.abs(s))  # tames counts like n_total, captures

    def __call__(self, g: E.Games) -> np.ndarray:
        z = np.clip((self._log(g.scal) - self.mu) / self.sd, -5, 5) / np.sqrt(g.scal.shape[1])
        op = g.heat_open.astype(np.float32)
        op /= np.sqrt(np.maximum(op.sum(1, keepdims=True), 1))
        ha = g.heat_all.astype(np.float32)
        ha = np.sqrt(ha / np.maximum(ha.sum(1, keepdims=True), 1))
        ws, wo, wa = self.w
        return np.concatenate([ws * z, wo * op, wa * ha], 1).astype(np.float32)


class LDA:
    """PCA to ``n_pca`` dims, then LDA to ``n_out`` dims (eigen-solver with shrinkage)."""

    def __init__(self, n_pca=256, n_out=128, shrink=1e-3):
        self.n_pca, self.n_out, self.shrink = n_pca, n_out, shrink

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LDA":
        self.m = X.mean(0)
        Xc = X - self.m
        _, _, vt = np.linalg.svd(Xc[np.random.default_rng(0).choice(len(X), min(len(X), 50_000), False)],
                                 full_matrices=False)
        self.P = vt[: self.n_pca].T
        Z = Xc @ self.P
        codes, y = np.unique(y, return_inverse=True)
        n = np.bincount(y)
        mu = np.zeros((len(codes), Z.shape[1]))
        np.add.at(mu, y, Z)
        mu /= n[:, None]
        R = Z - mu[y]
        Sw = R.T @ R / len(Z)
        Sb = (mu * n[:, None]).T @ mu / len(Z)  # Z is centred
        Sw += self.shrink * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
        vals, vecs = eigh(Sb, Sw)
        self.W = vecs[:, ::-1][:, : self.n_out]
        self.eig = vals[::-1][: self.n_out]
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.m) @ self.P @ self.W).astype(np.float32)


# ---------------------------------------------------------------- retrieval

def player_means(V: np.ndarray, owner: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n, V.shape[1]), np.float64)
    np.add.at(out, owner, V)
    return out / np.bincount(owner, minlength=n)[:, None]


def cosine_scores(fold: E.Fold, Vc: np.ndarray, Vq: np.ndarray) -> np.ndarray:
    C = player_means(Vc, fold.cand_owner, len(fold.cand_ids))
    Q = player_means(Vq, fold.query_owner, len(fold.question_ids))
    center = Vc.mean(0)  # pool statistics only (no labels)
    C, Q = C - center, Q - center
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return Q @ C.T


def dual_softmax(S: np.ndarray, tau: float) -> np.ndarray:
    L = S / tau
    a = L - L.max(1, keepdims=True)
    b = L - L.max(0, keepdims=True)
    pa = np.exp(a) / np.exp(a).sum(1, keepdims=True)
    pb = np.exp(b) / np.exp(b).sum(0, keepdims=True)
    return np.log(pa + 1e-30) + np.log(pb + 1e-30)


def assign_rerank(S: np.ndarray, tau: float = 0.02) -> np.ndarray:
    """Global one-to-one assignment (Hungarian on S) forced to rank 1; ranks 2-5 by dual softmax.

    Only valid if each candidate answers exactly one question (assumed for the test, supported by
    the top-1 statistics but not confirmed). Needs a square matrix.
    """
    from scipy.optimize import linear_sum_assignment
    D = dual_softmax(S, tau)
    r, c = linear_sum_assignment(-S)
    D[r, c] = D.max() + 1.0
    return D


METHODS = {
    "raw": dict(method="raw"),
    "raw_scal": dict(method="raw", w=(1, 0, 0)),
    "raw_open": dict(method="raw", w=(0, 1, 0)),
    "raw_all": dict(method="raw", w=(0, 0, 1)),
    "lda": dict(method="lda"),
    "lda_scal": dict(method="lda", w=(1, 0, 0), n_pca=46, n_out=46),
    "lda256": dict(method="lda", n_pca=384, n_out=256),
}


def fit_model(cfg: dict, train: E.Games):
    feat = Featurizer(*cfg.get("w", (1.0, 1.0, 1.0))).fit(train)
    if cfg["method"] == "raw":
        return feat
    counts = train.meta.player_id.value_counts()
    keep = train.meta.player_id.map(counts).to_numpy() >= 10
    lda = LDA(cfg.get("n_pca", 256), cfg.get("n_out", 128)).fit(feat(train.take(np.flatnonzero(keep))),
                                                                train.meta.player_id.to_numpy()[keep])
    return lambda g: lda(feat(g))


def run_eval(names: list[str], taus=(0.02, 0.05, 0.1)):
    g = E.load_train_black()
    split = E.get_split(g)
    is_eval = g.meta.player_id.isin(set(split["eval_players"])).to_numpy()
    train = g.take(np.flatnonzero(~is_eval))
    folds = [E.build_fold(g, f) for f in split["folds"]]
    print(f"train players {train.meta.player_id.nunique()} games {len(train.meta)}; eval folds {len(folds)}")
    rows = []
    for name in names:
        model = fit_model(METHODS[name], train)
        res = []
        for fold in folds:
            S = cosine_scores(fold, model(fold.cand), model(fold.query))
            r = {"plain": E.report(S, fold)}
            for t in taus:
                r[f"dual{t}"] = E.report(dual_softmax(S, t), fold)
            r["assign"] = E.report(assign_rerank(S), fold)
            res.append(r)
        for variant in res[0]:
            agg = {k: np.mean([r[variant][k] for r in res]) for k in res[0][variant]}
            rows.append({"method": name, "rerank": variant, **agg})
            print(rows[-1])
    df = pd.DataFrame(rows)
    out = Path("data/results/task1_baseline_eval.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(df)


def run_predict(name: str, tau: float | None, assign: bool = False):
    g = E.load_train_black()
    model = fit_model(METHODS[name], g)
    rows = []
    for split in ("public", "private"):
        fold = E.test_fold(split)
        S = cosine_scores(fold, model(fold.cand), model(fold.query))
        if assign:
            S = assign_rerank(S, tau or 0.02)
        elif tau:
            S = dual_softmax(S, tau)
        for q, top in zip(fold.question_ids, E.top5(S)):
            rows.append([q] + [fold.cand_ids[i] for i in top])
    sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
    validate(sub)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_assign" if assign else (f"_dual{tau}" if tau else "")
    out = OUT_DIR / f"task1_{name}{suffix}.csv"
    sub.to_csv(out, index=False)
    print(f"wrote {out} ({len(sub)} rows)")


def validate(sub: pd.DataFrame):
    sample = pd.read_csv("data/test/task1/tests/sample_submission_player.csv")
    assert list(sub.columns) == list(sample.columns), (sub.columns, sample.columns)
    assert len(sub) == 800 and sub.question_id.is_unique
    assert set(sub.question_id) == set(sample.question_id)
    tops = sub.iloc[:, 1:].to_numpy()
    assert all(len(set(r)) == 5 for r in tops)
    pref = sub.question_id.str.split("_").str[0].to_numpy()
    assert all(all(p.startswith(pr + "_") for p in r) for pr, r in zip(pref, tops))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "predict"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--method", default="lda")
    ap.add_argument("--tau", type=float)
    ap.add_argument("--assign", action="store_true", help="Hungarian one-to-one re-rank")
    a = ap.parse_args()
    if a.cmd == "eval":
        run_eval(a.methods)
    else:
        run_predict(a.method, a.tau, a.assign)
