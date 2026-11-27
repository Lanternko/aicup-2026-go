"""One-to-one post-processing on H1 (E-133, Fable consult 9 action 1).

    python -m task1.onetoone --diag runs/diag [--sys V]

Test pools (and every H1 fold) are 400 questions x 600 candidates and no candidate is the answer to two questions
(H1 by construction; test: top-1 collision counts match H1, see notes/fable_consult9.md). Per-question ranking
ignores that. Variants on the question x candidate score matrix S (V = t1_13 verifier):
  dual(tau, lam):  log_softmax_row(S / tau) + lam * log_softmax_col(S / tau)
  sink(tau, b):    log-domain Sinkhorn on [S / tau ; 200 dummy rows = b] (rows = 1 answer each, cols = 1 each)
  hung:            top-1 = linear assignment on S, ranks 2-5 = original order of the rest
Parameters are picked on folds {0,1} and scored on {2,3}, then swapped (never picked on all four).
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp, log_softmax

RANK_W = np.exp(-np.arange(5))


def per_q(S, truth):
    top = np.argsort(-S, 1)[:, :5]
    return ((top == truth[:, None]) * RANK_W).sum(1)


def dual(S, tau, lam):
    Z = S / tau
    return log_softmax(Z, 1) + lam * log_softmax(Z, 0)


def sink(S, tau, b, iters=50):
    nq, nc = S.shape
    L = np.concatenate([S / tau, np.full((nc - nq, nc), b)])
    for _ in range(iters):
        L = L - logsumexp(L, 1, keepdims=True)
        L = L - logsumexp(L, 0, keepdims=True)
    return L[:nq]


def hung(S):
    r, c = linear_sum_assignment(-S)
    out = S.copy()
    out[r, c] = S.max() + 1e3  # assigned candidate goes first, the rest keep their order
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", default="runs/diag")
    ap.add_argument("--sys", default="V")
    ap.add_argument("--pools", default="", help="dir of hgbfix --save_S files {variant}_{pool}_{k}.npz")
    a = ap.parse_args()
    if a.pools:
        return pools(Path(a.pools))
    F = [np.load(Path(a.diag) / f"S_fold{i}.npz") for i in range(4)]
    S = [f[a.sys].astype(np.float64) for f in F]
    T = [f["truth"] for f in F]
    Z = [f["sizes"] for f in F]
    for i, t in enumerate(T):
        assert len(set(t.tolist())) == len(t), f"fold {i}: answers not unique"
    base = [per_q(s, t) for s, t in zip(S, T)]
    b_all = np.concatenate(base)
    print(f"{a.sys} base H1 {b_all.mean():.4f}  per fold " + " ".join(f"{x.mean():.4f}" for x in base))

    taus = [0.25, 0.5, 1, 2, 4]
    grid = {f"dual t{t} l{l}": (lambda s, t=t, l=l: dual(s, t, l)) for t, l in itertools.product(taus, [0.25, 0.5, 1])}
    grid |= {f"sink t{t} b{b}": (lambda s, t=t, b=b: sink(s, t, b)) for t, b in itertools.product(taus, [-2, 0, 2])}
    grid["hung"] = hung
    res = {k: [per_q(fn(s), t) for s, t in zip(S, T)] for k, fn in grid.items()}

    print("\n== full grid (all 4 folds, optimistic; for reading the surface only)")
    for k, r in res.items():
        d = np.concatenate(r) - b_all
        print(f"  {k:16s} {np.concatenate(r).mean():.4f} ({d.mean():+.4f})  folds " + " ".join(f"{(x - y).mean():+.4f}" for x, y in zip(r, base)))

    print("\n== cross-picked (pick on one pair of folds, score the other)")
    z_all = np.concatenate(Z)
    for fam in ("dual", "sink", "hung"):
        keys = [k for k in res if k.startswith(fam)]
        out = [None] * 4
        for pick, score in (((0, 1), (2, 3)), ((2, 3), (0, 1))):
            best = max(keys, key=lambda k: np.concatenate([res[k][i] for i in pick]).mean())
            print(f"  {fam}: picked on {pick} -> {best}")
            for i in score:
                out[i] = res[best][i]
        o = np.concatenate(out)
        d = o - b_all
        print(f"  {fam:5s} H1 {o.mean():.4f}  delta {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f}  "
              + "  ".join(f"@{n} {(o - b_all)[z_all == n].mean():+.4f}" for n in np.unique(z_all))
              + f"  | top-1 changed {np.mean([(np.argmax(grid['hung'](s), 1) != s.argmax(1)).mean() for s in S]):.3f} (hung)")
    print("done")


def pools(d: Path):
    """Fixed settings (picked on H1 above) applied to every saved pool; paired deltas vs the same variant unprocessed."""
    post = {"sink t0.5": lambda s: sink(s, 0.5, 0), "sink t0.25": lambda s: sink(s, 0.25, 0),
            "sink t1": lambda s: sink(s, 1, 0), "hung": hung, "dual t1 l1": lambda s: dual(s, 1, 1)}
    files = sorted(d.glob("*.npz"))
    groups = {}
    for f in files:
        var, pool, _ = f.stem.rsplit("_", 2)
        groups.setdefault((var, pool), []).append(np.load(f))
    ref = {}
    for (var, pool), L in sorted(groups.items(), key=lambda kv: (kv[0][0] != "base", kv[0])):
        for z in L:
            assert len(set(z["truth"].tolist())) == len(z["truth"]), f"{var} {pool}: answers not unique"
        b = np.concatenate([per_q(z["S"].astype(np.float64), z["truth"]) for z in L])
        sz = np.concatenate([z["sizes"] for z in L])
        ref.setdefault(pool, b) if var == "base" else None
        line = f"{var:6s} {pool:5s} n={len(b)} {L[0]['S'].shape}  raw {b.mean():.4f}"
        if var != "base" and pool in ref:
            line += f" (vs base {(b - ref[pool]).mean():+.4f})"
        print(line)
        for k, fn in post.items():
            o = np.concatenate([per_q(fn(z["S"].astype(np.float64)), z["truth"]) for z in L])
            dd = o - b
            print(f"    {k:11s} {o.mean():.4f} ({dd.mean():+.4f} +- {dd.std() / np.sqrt(len(dd)):.4f})  "
                  + "  ".join(f"@{n} {dd[sz == n].mean():+.4f}" for n in np.unique(sz))
                  + (f"  | vs base raw {(o - ref[pool]).mean():+.4f}" if pool in ref else ""))
    print("done")


if __name__ == "__main__":
    main()
