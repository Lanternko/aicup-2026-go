"""HGB on cross-fitted rank-policy features over all training games.

    python -m task2.polhgb [--out data/runs/polhgb]

Two rank policies were trained on the two player folds of the training games
(``rankpolicy.py --exclude fold{1,0}_rows.npy`` -> runs/pf0, runs/pf1) and each scored the other
fold plus the validation and test games (``polfeat.py dump`` -> feat.npz). So every training
game has out-of-fold features and the HGB can use all ~770k games (the KataGo model has 42k).
Validation/test games get the average of the HGB log-probs from both policies' features.
Writes ``<out>/logp.npz`` in the rankseq layout (val_logp aligned with ``val_rows``,
test_rows, test_logp) for ``kgmodel predict --add``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import evalkit as E
from .baseline import aggregate

SEQ = Path("data/seq/task2_seq.npz")
FOLDS = ("data/kg/fold0_rows.npy", "data/kg/fold1_rows.npy")
FEATS = ("data/runs/pf0/feat.npz", "data/runs/pf1/feat.npz")  # pf0 trained on fold 0, scored fold 1


def lookup(path, rows):
    z = np.load(path)
    pos = {r: i for i, r in enumerate(z["rows"])}
    return z["feat"][[pos[r] for r in rows]]


def base(seq, rows):
    n = (seq["moves"][rows] != 362).sum(1)
    return np.stack([n, seq["black"][rows], seq["hd"][rows]], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/runs/polhgb")
    ap.add_argument("--max_iter", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--leaves", type=int, default=63)
    a = ap.parse_args()
    seq = dict(np.load(SEQ))  # load once (npz members are re-read on every access)
    f0, f1 = (np.load(f) for f in FOLDS)
    tr = np.concatenate([f0, f1])
    # fold-0 games were scored by the fold-1 policy and vice versa
    Xtr = np.vstack([lookup(FEATS[1], f0), lookup(FEATS[0], f1)])
    Xtr = np.hstack([base(seq, tr), Xtr])
    ytr = seq["label"][tr]
    print(f"HGB on {len(tr)} games x {Xtr.shape[1]} features", flush=True)
    clf = HistGradientBoostingClassifier(max_iter=a.max_iter, learning_rate=a.lr, max_leaf_nodes=a.leaves,
                                         l2_regularization=1.0, early_stopping=True, validation_fraction=0.05,
                                         n_iter_no_change=30, random_state=0).fit(Xtr, ytr)
    print(f"{clf.n_iter_} iters", flush=True)
    del Xtr

    def logp(rows):
        b = base(seq, rows)
        lp = [np.log(np.clip(clf.predict_proba(np.hstack([b, lookup(f, rows)])), 1e-6, 1)) for f in FEATS]
        return (lp[0] + lp[1]) / 2

    val_rows = seq["val_rows"]
    uval = np.unique(val_rows)
    lv = logp(uval)
    pos = {r: i for i, r in enumerate(uval)}
    val_logp = lv[[pos[r] for r in val_rows]]
    test_rows = np.flatnonzero(seq["group"] >= 2)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "logp.npz", val_logp=val_logp.astype(np.float32), test_rows=test_rows,
             test_logp=logp(test_rows).astype(np.float32))
    print(f"wrote {out / 'logp.npz'}")

    # same 813 questions as the KataGo model's validation
    k = np.load("data/task2_probs/kg_val.npz")
    keep = np.isin(seq["val_owner"], k["q"])
    lp = val_logp[keep]
    print(f"per-game acc {np.mean(lp.argmax(1) == k['truth'][k['owner']]):.3f}")
    for T in (1, 2, 3, 4, 6, 8, 12):
        r = E.report(E.decide(aggregate(lp, k["owner"], len(k["q"]), T)), k["truth"], k["sizes"])
        print(f"T={T:>2}: " + " ".join(f"{n} {v:.3f}" for n, v in r.items()))


if __name__ == "__main__":
    main()
