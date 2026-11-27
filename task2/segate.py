"""SE gate 0: does the frozen Strength Estimator add anything on top of ens30? (validation only, no fingerprint)

    python -m task2.segate data/results/se_val.npz [--base ens30] [--C 1.0]

Per question, the SE move scores (task2/sefeat.py) are pooled into 12 columns: mean and std of the
player's own-move scores and the opponent's move scores in three phases (moves 0-59, 60-149, 150+).
A multinomial logistic regression on [base logp, SE columns] is cross-fitted over 5 folds of the
validation players and compared, question by question, with (a) the base ensemble as is and (b) the same
regression on the base logp alone (so a calibration gain is not credited to SE). Pass: >= +0.003 and
> 1.5 SE against (b), no N bucket clearly negative.
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import evalkit as E
from .setens import norm
from .valsim import boot_se

PHASES = ((0, 60), (60, 150), (150, 10_000))


def se_columns(se, black_rows, owner, nq_total):
    s, off = se["score"].astype(np.float32), se["off"]
    G = len(off) - 1
    cols = np.zeros((nq_total, 12), np.float32)
    acc = [[[] for _ in range(6)] for _ in range(nq_total)]
    for g in range(G):
        x = s[off[g]:off[g + 1]]
        t = np.arange(len(x))
        own = (t % 2 == 0) == bool(black_rows[g])
        q = owner[g]
        for side, msk in enumerate((own, ~own)):
            for ph, (lo, hi) in enumerate(PHASES):
                k = msk & (t >= lo) & (t < hi)
                acc[q][side * 3 + ph].append(x[k])
    for q in range(nq_total):
        for j in range(6):
            v = np.concatenate(acc[q][j]) if acc[q][j] else np.zeros(0)
            cols[q, 2 * j] = v.mean() if len(v) else np.nan
            cols[q, 2 * j + 1] = v.std() if len(v) > 1 else np.nan
    # questions with no endgame moves: fill with the column mean
    m = np.nanmean(cols, 0)
    i = np.where(np.isnan(cols))
    cols[i] = m[i[1]]
    return cols


def cv_lr(X, y, folds, C):
    out = np.zeros((len(y), 10))
    for j in np.unique(folds):
        tr, te = folds != j, folds == j
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        out[te] = lr.predict_log_proba(sc.transform(X[te]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("se")
    ap.add_argument("--base", default="ens30")
    ap.add_argument("--C", type=float, default=1.0)
    a = ap.parse_args()
    s = np.load("data/seq/task2_seq.npz")
    truth, nq, owner, vrows = s["val_truth"], s["val_sizes"], s["val_owner"], s["val_rows"]
    se = np.load(a.se)
    assert (se["rows"] == vrows).all()
    players = np.array([q["player_id"] for q in E.get_split(E.load_train())["questions"]])
    up, pinv = np.unique(players, return_inverse=True)
    folds = np.random.default_rng(0).permutation(len(up))[pinv] % 5
    base = norm(np.load(f"data/task2_probs/{a.base}_val.npz")["logp"])
    cols = se_columns(se, s["black"][vrows], owner, len(truth))

    sc = lambda L: E.score(E.decide(np.exp(L)), truth)
    print("per-label mean own-move SE (all phases pooled ~ col 0/2/4):")
    for r in range(10):
        print(f"  {E.RANKS[r]:>3s}  " + " ".join(f"{x:+.2f}" for x in cols[truth == r][:, [0, 2, 4, 6, 8, 10]].mean(0)))
    se_only = cv_lr(np.c_[cols, np.log(nq)], truth, folds, a.C)
    lr_base = cv_lr(base, truth, folds, a.C)
    lr_both = cv_lr(np.c_[base, cols], truth, folds, a.C)
    s0, s1, s2, s3 = sc(base), sc(lr_base), sc(lr_both), sc(se_only)
    print(f"SE alone (LR on 12 cols + log N) {s3.mean():.4f}")
    print(f"{a.base} raw {s0.mean():.4f} | LR({a.base}) {s1.mean():.4f} | LR({a.base}+SE) {s2.mean():.4f}")
    for nm, ref in (("vs raw", s0), ("vs LR(base)", s1)):
        d = s2 - ref
        print(f"  {nm:12s} {d.mean():+.4f} ± {boot_se(d, players):.4f}   by N 5/10/15/20: "
              + " ".join(f"{d[nq == m].mean():+.4f}" for m in (5, 10, 15, 20)))
    nll = lambda L: -L[np.arange(len(truth)), truth].mean()
    print(f"NLL raw {nll(base):.4f}  LR(base) {nll(lr_base):.4f}  LR(base+SE) {nll(lr_both):.4f}  SE alone {nll(se_only):.4f}")
    np.savez("data/results/segate_val.npz", cols=cols, lr_both=lr_both, lr_base=lr_base)


if __name__ == "__main__":
    main()
