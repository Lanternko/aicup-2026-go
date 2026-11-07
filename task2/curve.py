"""Score vs number of games per question, up to 80 games (does the curve keep rising or flatten?).

Per-game model: HGB on the cross-fitted rank-policy features (as ``polhgb``), trained on fold-0
players (features from the fold-1 policy) and applied to fold-1 players (features from the fold-0
policy), so both the features and the HGB are out-of-player for the evaluated games. For every
(player, colour) in fold 1 with >= 80 games we draw questions of N games and aggregate log-probs with
temperature T (best T per N reported). Scores are averaged per rank, then over ranks (balanced).

    python -m task2.curve
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import evalkit as E
from .baseline import aggregate
from .polhgb import FEATS, FOLDS, SEQ, base, lookup

NS = (1, 2, 5, 10, 20, 40, 80)
TS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


def main():
    rng = np.random.default_rng(0)
    seq = dict(np.load(SEQ))
    f0, f1 = (np.load(f) for f in FOLDS)
    tr = rng.choice(f0, min(len(f0), 250_000), replace=False)
    X = np.hstack([base(seq, tr), lookup(FEATS[1], tr)])
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, max_leaf_nodes=63, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.05, n_iter_no_change=20,
                                         random_state=0).fit(X, seq["label"][tr])
    print(f"HGB {clf.n_iter_} iters on {len(tr)} fold-0 games", flush=True)

    meta = E.load_train().meta
    key = (meta.player_id + "|" + meta.color).to_numpy()
    k1 = key[f1]
    uk, inv, cnt = np.unique(k1, return_inverse=True, return_counts=True)
    good = np.flatnonzero(cnt >= max(NS))
    sel = np.isin(inv, good)
    rows = f1[sel]
    lp = np.log(np.clip(clf.predict_proba(np.hstack([base(seq, rows), lookup(FEATS[0], rows)])), 1e-6, 1))
    owner_key = inv[sel]
    truth_key = np.zeros(len(uk), int)
    truth_key[owner_key] = seq["label"][rows]
    by_key = {k: np.flatnonzero(owner_key == k) for k in good}
    ranks = truth_key[good]
    print(f"{len(good)} (player, colour) keys with >= {max(NS)} games; per rank {np.bincount(ranks, minlength=10)}")
    np.savez("data/task2_probs/curve_fold1.npz", rows=rows, lp=lp.astype(np.float32), key=owner_key, label=seq["label"][rows])
    print(f"per-game acc {np.mean(lp.argmax(1) == seq['label'][rows]):.3f}")

    for n in NS:
        reps = max(1, 160 // n)
        idx, own, tru = [], [], []
        q = 0
        for k in good:
            for _ in range(reps):
                idx.append(rng.choice(by_key[k], n, replace=False))
                own.append(np.full(n, q))
                tru.append(truth_key[k])
                q += 1
        idx, own, tru = np.concatenate(idx), np.concatenate(own), np.array(tru)
        best = None
        for T in TS:
            s = E.score(E.decide(aggregate(lp[idx], own, q, T)), tru)
            bal = np.mean([s[tru == r].mean() for r in range(10) if (tru == r).any()])
            if best is None or bal > best[0]:
                best = (bal, T, s, E.decide(aggregate(lp[idx], own, q, T)))
        bal, T, s, pred = best
        per = " ".join(f"{E.RANKS[r]}:{s[tru == r].mean():.2f}" for r in range(10) if (tru == r).any())
        print(f"N={n:>2} T={T:>2} score {bal:.3f} exact {np.mean(pred == tru):.3f} "
              f"|err|>=2 {np.mean(np.abs(pred - tru) >= 2):.3f} | {per}", flush=True)


if __name__ == "__main__":
    main()
