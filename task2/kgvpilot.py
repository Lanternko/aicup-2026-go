"""Pilot: does deeper KataGo search (``kgfeat --visits 32 --t0 20``, chunks in ``data/kgv/``) help?

Same 4000 balanced training games and the games of 332 validation questions (``data/kgv/rows_*``);
HGB on the 1-visit features vs. the same with the main-net columns from the searched analysis
(turns >= 20) vs. both, each with and without the rank-policy features. Per-game accuracy and log
loss (averaged over seeds) are the main signal; the question score on 332 questions is noisy.

    python -m task2.kgvpilot [--pol data/runs/p1/moves.npz]
"""
from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd

from . import evalkit as E
from .baseline import TEMPS, aggregate
from .kgmodel import KG_DIR, SEQ, fit, game_features

KGV_DIR = KG_DIR.parent / "kgv"


def load(pattern: str):
    rows, feat, nt = [], [], []
    for f in sorted(glob.glob(str(pattern))):
        z = np.load(f)
        rows.append(z["rows"]), feat.append(z["feat"].astype(np.float32)), nt.append(z["n_turns"])
    return np.concatenate(rows), np.concatenate(feat), np.concatenate(nt)


def subset(rows_all, feat_all, nt_all, rows):
    pos = {r: i for i, r in enumerate(rows_all)}
    idx = np.array([pos[r] for r in rows])
    return feat_all[idx], nt_all[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol", default="data/runs/p1/moves.npz")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    seq = np.load(SEQ)
    r1, f1, n1 = load(KG_DIR / "chunk_*.npz")
    rv, fv, _ = load(KGV_DIR / "c_*.npz")
    pq = np.load(KGV_DIR / "pval_q.npy")
    keep = np.isin(seq["val_owner"], pq)
    va_rows, owner = seq["val_rows"][keep], seq["val_owner"][keep]
    remap = {q: i for i, q in enumerate(pq)}
    owner = np.array([remap[o] for o in owner])
    truth, sizes = seq["val_truth"][pq], seq["val_sizes"][pq]
    tr_rows = np.load(KGV_DIR / "rows_ptrain.npy")
    missing = np.setdiff1d(np.concatenate([tr_rows, va_rows]), rv)
    assert len(missing) == 0, f"{len(missing)} pilot games not analysed yet"

    def feats(rows):
        f, nt = subset(r1, f1, n1, rows)
        g, _ = subset(rv, fv, np.zeros(len(rv), int), rows)
        deep = f.copy()
        T = min(f.shape[1], g.shape[1])
        m = ~np.isnan(g[:, :T, 0])
        deep[:, :T, :4] = np.where(m[:, :, None], g[:, :T, :4], f[:, :T, :4])
        b, hd = seq["black"][rows], seq["hd"][rows]
        X1, _ = game_features(f, nt, b, hd)
        Xd, _ = game_features(deep, nt, b, hd)
        P = None
        if a.pol:
            from .polfeat import features
            P = features(a.pol, rows)
        return X1, Xd, P

    tr, va = feats(tr_rows), feats(va_rows)
    y, gt = seq["label"][tr_rows], truth[owner]
    sets = {"1visit": lambda X: X[0], "deep": lambda X: X[1], "both": lambda X: np.hstack([X[0], X[1]])}
    if a.pol:
        sets.update({k + "+pol": (lambda f: lambda X: np.hstack([f(X), X[2]]))(f) for k, f in list(sets.items())})
    res = []
    for name, f in sets.items():
        Xtr, Xva = f(tr), f(va)
        lps = []
        for s in range(a.seeds):
            clf = fit(Xtr, y, seed=s)
            lps.append(np.log(np.clip(clf.predict_proba(Xva), 1e-6, 1)))
        acc = np.mean([(lp.argmax(1) == gt).mean() for lp in lps])
        nll = np.mean([-lp[np.arange(len(gt)), gt].mean() for lp in lps])
        w1 = np.mean([(np.abs(lp.argmax(1) - gt) <= 1).mean() for lp in lps])
        lp = np.mean(lps, 0)
        sc = {T: E.report(E.decide(aggregate(lp, owner, len(pq), T)), truth, sizes)["score"] for T in TEMPS}
        bestT = max(sc, key=sc.get)
        res.append(dict(set=name, game_acc=acc, within1=w1, nll=nll, score=sc[bestT], T=bestT))
        print(res[-1], flush=True)
    print(pd.DataFrame(res).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
