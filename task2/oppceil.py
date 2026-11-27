"""Ceiling of opponent identification for Task 2: how much would the validation score gain if the rank of
every training-player opponent were known?

    python -m task2.oppceil [--run data/runs/oppid_g] [--base ens30]

Opponent IDs are not in the SGFs, so the true opponent rank is not available. Two estimates instead:

A. Dose-response on real data. With the E-139 identification (all classes kept, f ~ 0.8), group the validation
   questions by how many of their games fall in the top cosine bucket (precision ~0.82) and report the gain of
   the cross-fitted adjustment per group. If confident identifications are worth a lot, the gain must grow with
   their number.

B. Simulation. M[target rank, opponent rank] is estimated from the top-bucket games (so it still contains ~18%
   wrong matches and is a bit too flat). For a share f of the games an opponent rank is drawn from M[truth] and
   log M[:, r] is added to the base log-probabilities. This assumes the opponent's rank is independent of the
   base model's error given the true rank, and independent across the games of a question: an upper bound.
   The same simulation at the real top-bucket share is compared with the real top-bucket-only gain as a check.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import evalkit as E
from . import oppid_eval as O
from . import valsim as V

TOPK = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="data/runs/oppid_g")
    ap.add_argument("--base", default="ens30")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    run = Path(a.run)
    s = np.load("data/seq/task2_seq.npz")
    pl = np.load("data/seq/task2_player.npy")
    label, vrows, owner, truth = s["label"], s["val_rows"], s["val_owner"], s["val_truth"]
    cz = np.load(run / "classes.npz")
    W, cls = cz["W"].astype(np.float32), cz["cls_players"]
    first = np.full(pl.max() + 1, -1)
    first[pl[pl >= 0][::-1]] = np.flatnonzero(pl >= 0)[::-1]
    crank = label[first[cls]]

    def top(name, rows_wanted):
        z = np.load(run / f"pred_{name}.npz")
        pos = {r: i for i, r in enumerate(z["rows"])}
        e = z["emb"].astype(np.float32)[[pos[r] for r in rows_wanted]]
        n = np.linalg.norm(e, axis=1, keepdims=True)
        e = e / np.maximum(n, 1e-6)
        c1 = np.zeros(len(e), np.float32)
        c2 = np.zeros(len(e), np.float32)
        i1 = np.zeros(len(e), np.int64)
        for i in range(0, len(e), 4096):
            sim = e[i:i + 4096] @ W.T
            ix = np.argpartition(-sim, 2, axis=1)[:, :2]
            sv = np.take_along_axis(sim, ix, 1)
            o = np.argsort(-sv, axis=1)
            ix, sv = np.take_along_axis(ix, o, 1), np.take_along_axis(sv, o, 1)
            c1[i:i + 4096], c2[i:i + 4096], i1[i:i + 4096] = sv[:, 0], sv[:, 1], ix[:, 0]
        return c1, c2, i1, n[:, 0] > 1e-6

    c1, c2, i1, ok = top("valq_opp", vrows)
    h1, h2, hi, _ = top("ho", cz["ho"])
    hit = hi == cz["ho_lab"]
    edges = np.quantile(h1[hit], [0.1, 0.35, 0.7])
    medges = np.quantile((h1 - h2)[hit], [0.2, 0.6])
    nm = len(medges) + 1
    nb = (len(edges) + 1) * nm + 1
    bk = np.where(ok, O.buckets(c1, c2, edges, medges), nb - 1)
    mr = np.where(ok, crank[i1], 0)
    topb = (bk >= len(edges) * nm) & (bk < nb - 1)

    _, _, _, _, _, _, players, nq = V.load()
    up = np.unique(players)
    half = dict(zip(up, np.random.default_rng(123).permutation(len(up)) % 2))
    half = np.array([half[p] for p in players])
    L = np.load(f"data/task2_probs/{a.base}_val.npz")["logp"]
    Q = len(truth)
    s0 = V.score(L, truth)
    print(f"base {a.base}: {s0.mean():.4f}; exact {(E.decide(np.exp(L)) == truth).mean():.4f}; "
          f"within one {(np.abs(E.decide(np.exp(L)) - truth) <= 1).mean():.4f}")
    print(f"top-bucket games (cos >= {edges[-1]:.3f}): {topb.mean():.3f}; |matched - target| <= 1: "
          f"{(np.abs(mr - truth[owner]) <= 1)[topb].mean():.3f}")

    # ---- A: dose-response on real identifications
    print("\nA. real identification, all classes kept (f ~ 0.8), w 0.3")
    cnt = np.bincount(owner[topb], minlength=Q)
    for name, minb in (("cos>=0.42 games", 2 * nm), ("top bucket only", 3 * nm)):
        A = O.adjust(bk, mr, owner, truth, half, Q, nb, minb)
        d = V.score(L + 0.3 * A, truth) - s0
        print(f"  {name}: {d.mean():+.4f} ± {V.boot_se(d, players):.4f}")
        for lo, hi_ in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 99)):
            m = (cnt >= lo) & (cnt <= hi_)
            if m.sum():
                print(f"    top-bucket games in question {lo}-{hi_}: {m.sum():5d} questions  base {s0[m].mean():.4f}"
                      f"  gain {d[m].mean():+.4f}")
        sh = cnt / nq
        for lo, hi_ in ((0, 0.001), (0.001, 0.15), (0.15, 0.3), (0.3, 1.01)):
            m = (sh >= lo) & (sh < hi_)
            if m.sum():
                print(f"    share of question identified [{lo:.2f},{hi_:.2f}): {m.sum():5d} questions  base {s0[m].mean():.4f}"
                      f"  gain {d[m].mean():+.4f}")
    real_top = d.mean()

    # ---- B: simulated oracle
    M = np.ones((10, 10))
    np.add.at(M, (truth[owner][topb], mr[topb]), 1)
    M /= M.sum(1, keepdims=True)
    print("\nP(|opponent rank - target| = 0 / 1 / >=2) from top-bucket games, by target rank:")
    for t in range(10):
        r = np.arange(10)
        print(f"  {E.RANKS[t]:>3s}: {M[t, t]:.2f} / {M[t][np.abs(r - t) == 1].sum():.2f} / {M[t][np.abs(r - t) >= 2].sum():.2f}")
    logM = np.log(M)
    cum = M.cumsum(1)
    print(f"\nB. simulated oracle on {a.base} (independent opponents; upper bound). gain vs base by weight")
    print(f"   (check: real top-bucket-only gain at share {topb.mean():.3f} was {real_top:+.4f} with w 0.3)")
    ws = (0.3, 0.5, 1.0)
    print("   share f   " + "".join(f"   w{w:<4}" for w in ws) + "   exact@w1  within1@w1")
    for f in (round(float(topb.mean()), 3), 0.2, 0.4, 0.6, 0.8, 1.0):
        g = {w: [] for w in ws}
        ex, w1 = [], []
        for r in range(a.reps):
            rng = np.random.default_rng(50 + r)
            sel = rng.random(len(owner)) < f
            ro = (rng.random(len(owner))[:, None] > cum[truth[owner]]).sum(1).clip(0, 9)
            A = np.zeros((Q, 10))
            np.add.at(A, owner[sel], logM[:, ro[sel]].T)
            for w in ws:
                g[w].append((V.score(L + w * A, truth) - s0).mean())
            p = E.decide(np.exp(L + A))
            ex.append((p == truth).mean())
            w1.append((np.abs(p - truth) <= 1).mean())
        print(f"   {f:7.3f}   " + "".join(f" {np.mean(g[w]):+.4f}" for w in ws) + f"   {np.mean(ex):.4f}    {np.mean(w1):.4f}")


if __name__ == "__main__":
    main()
