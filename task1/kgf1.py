"""Per-game KataGo rank-policy features for the Task 1 added test format.

The Task 2 fine-tuned KataGo human-SL rank model (kfz) scores every move of the eval-player and
added-test games (``data/kg1/run_t1kg.sh`` on the GPU boxes; rows packed from task1v2_seq.npz,
``black`` = the row's player is black). ``polfeat.py dump`` turns that into 320 numbers per game:
[own heads, opp heads] x [target's moves, opponent's moves] x 4 phases x (mean log p per rank,
same minus its mean over ranks). Here they become a style vector (z-score + PCA whitening, fit
unsupervised on every scored game) and two scalars: the expected rank of the target player's
moves and how predictable they are (mean log p).

    python -m task1.kgf1 build   # data/kg1/runs/t1kgx{0,1}/feat_{own,opp}.npz -> data/kg1/t1kg_feat.npz
    python -m task1.kgf1 diag    # KataGo vector alone on the two eval folds
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

OUT = Path("data/kg1/t1kg_feat.npz")
L_OWN = slice(60, 70)  # own heads, target's moves, all-game phase: mean log p per rank
N_PCA = 64


def build(tag="t1kgx"):
    """tag t1kgx: cross-fitted kfl0/kfl1 (each eval game scored by the model that never saw it -- every
    Task 1 training game is also a Task 2 training game); t1kg: kfz (saw all eval games: leaks)."""
    rows, feat = [], []
    for k in range(2):
        part = np.load(f"data/kg1/{tag}_part{k}.npz")
        fo, fp = (np.load(f"data/kg1/runs/{tag}{k}/feat_{s}.npz") for s in ("own", "opp"))
        assert (fo["rows"] == fp["rows"]).all()
        rows.append(part["erow"][fo["rows"]])
        feat.append(np.concatenate([fo["feat"], fp["feat"]], 1).astype(np.float32))
    rows, feat = np.concatenate(rows), np.concatenate(feat)
    o = np.argsort(rows)
    np.savez(OUT if tag == "t1kgx" else OUT.with_name(f"{tag}_feat.npz"), erow=rows[o], feat=feat[o])
    print("wrote", OUT, feat.shape, "NaN frac", float(np.isnan(feat).mean()))


class KG:
    """Row lookup (Games.meta['erow']) -> whitened style vector, expected rank, predictability."""

    def __init__(self, path=OUT, n_pca=N_PCA):
        z = np.load(path)
        self.rows, X = z["erow"], z["feat"].astype(np.float64)
        L = np.nan_to_num(X[:, L_OWN], nan=np.nanmean(X[:, L_OWN]))
        p = np.exp(L - L.max(1, keepdims=True))
        self.rank = (p / p.sum(1, keepdims=True)) @ np.arange(10.0)
        self.pred = L.mean(1)
        mu = np.nanmean(X, 0)
        X = np.where(np.isnan(X), mu, X)
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
        self.vec = (U[:, :n_pca] * np.sqrt(len(X))).astype(np.float32)  # whitened principal components
        print(f"KG features {X.shape}; top-{n_pca} PCA keeps {float((S[:n_pca] ** 2).sum() / (S ** 2).sum()):.3f}",
              flush=True)

    def _idx(self, g):
        r = g.meta.erow.to_numpy()
        i = np.minimum(np.searchsorted(self.rows, r), len(self.rows) - 1)
        assert (self.rows[i] == r).all(), "rows missing from KataGo features"
        return i

    def __call__(self, g):
        return self.vec[self._idx(g)]

    def scalars(self, g):
        i = self._idx(g)
        return self.rank[i], self.pred[i]


def diag():
    from . import eval2 as V
    from . import evalkit as E
    kg = KG()
    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    split = V.get_split(g)
    for i, fd in enumerate(split["folds"]):
        f = E.build_fold(g, fd)
        for name, fn in (("pca", kg), ("rank+pred", lambda x: np.stack(kg.scalars(x), 1))):
            print(f"fold{i} {name}", {k: round(v, 4) for k, v in V.report(V.scores(f, fn(f.cand), fn(f.query), "mean"), f).items()},
                  flush=True)


if __name__ == "__main__":
    {"build": build, "diag": diag}[sys.argv[1]]()
