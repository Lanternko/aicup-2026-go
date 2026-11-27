"""Late interaction (MaxSim over positions) as a top-k re-ranker on H1 -- 11-17 diagnostic (E-132).

    python -m task1.latein --diag runs/diag --dump ../aicup-go-task2/runs/kgid1 [--k 20]

Every system so far pools positions -> game -> player before comparing, which washes out "this exact shape /
joseki also appears in one of the candidate's games". Here, for V's top-k candidates of each question:
  LI(q, c) = mean over the question's positions p of max over the candidate's positions r of cos(p, r)
using the kgid1 dump (<= 96 own positions per game, 256-d head output). Variants: all positions; only pairs within
+-win turns of each other; opening only (turn < 50). Reported: LI alone inside the top k, and V + w * LI
(both z-scored over the question's top k), per query size and colour. w is chosen on H1 -> optimistic, it is a
diagnostic: a real gain would go into the HGB as features.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

RANK_W = np.exp(-np.arange(5))


def score(S, truth):
    top = np.argsort(-S, 1)[:, :5]
    return ((top == truth[:, None]) * RANK_W).sum(1)


def zs(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", default="runs/diag")
    ap.add_argument("--dump", default="../aicup-go-task2/runs/kgid1")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--win", type=int, default=20)
    ap.add_argument("--w", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    a = ap.parse_args()
    t0 = time.time()
    dump = Path(a.dump)
    Z = np.load(dump / "dump_z.npy", mmap_mode="r")
    TU = np.load(dump / "dump_turns.npy", mmap_mode="r")
    NV = np.load(dump / "dump_nv.npy")
    variants = ("all", f"win{a.win}", "open50")
    res = {v: {w: [] for w in [0.0, None] + a.w} for v in variants}
    sizes_all, black_all, base_all = [], [], []
    for fi in range(4):
        d = np.load(Path(a.diag) / f"S_fold{fi}.npz")
        SV, truth, sizes = d["V"], d["truth"], d["sizes"]
        top = np.argsort(-SV, 1)[:, :a.k]
        ce, co, qe, qo = d["cand_erow"], d["cand_owner"], d["query_erow"], d["query_owner"]
        rows = np.unique(np.concatenate([ce, qe]))
        pos = {r: i for i, r in enumerate(rows)}
        Zr = np.asarray(Z[np.sort(rows)], np.float32)  # rows already sorted by np.unique
        Zr /= np.linalg.norm(Zr, axis=2, keepdims=True) + 1e-9
        Tr = np.asarray(TU[rows]).astype(np.int32)
        valid = np.arange(Z.shape[1])[None] < NV[rows][:, None]
        cand_games = [np.flatnonzero(co == c) for c in range(co.max() + 1)]
        nq = len(truth)
        LI = {v: np.zeros((nq, a.k), np.float32) for v in variants}
        for q in range(nq):
            qg = [pos[r] for r in qe[qo == q]]
            P = np.concatenate([Zr[i][valid[i]] for i in qg])
            Pt = np.concatenate([Tr[i][valid[i]] for i in qg])
            for j, c in enumerate(top[q]):
                cg = [pos[r] for r in ce[cand_games[c]]]
                R = np.concatenate([Zr[i][valid[i]] for i in cg])
                Rt = np.concatenate([Tr[i][valid[i]] for i in cg])
                G = P @ R.T
                LI["all"][q, j] = G.max(1).mean()
                near = np.abs(Pt[:, None] - Rt[None, :]) <= a.win
                LI[f"win{a.win}"][q, j] = np.where(near, G, -1).max(1).mean()
                o = Pt < 50
                LI["open50"][q, j] = (np.where(near[o] & (Rt[None, :] < 60), G[o], -1).max(1).mean()
                                      if o.any() else 0.0)
        # truth position inside the top k (-1 if outside: re-ranking cannot fix it)
        tpos = np.array([np.flatnonzero(top[q] == truth[q])[0] if (top[q] == truth[q]).any() else -1 for q in range(nq)])
        Vk = np.take_along_axis(SV, top, 1)
        base = score(Vk, np.where(tpos < 0, a.k + 99, tpos))
        base_all.append(base)
        for v in variants:
            Lz, Vz = zs(LI[v]), zs(Vk)
            for w in res[v]:
                S = Lz if w is None else Vz + w * Lz
                res[v][w].append(score(S, np.where(tpos < 0, a.k + 99, tpos)))
        sizes_all.append(sizes)
        black_all.append(np.bincount(qo, d["query_black"]) / np.bincount(qo))
        print(f"fold {fi} done ({time.time() - t0:.0f}s); truth in top {a.k}: {(tpos >= 0).mean():.3f}", flush=True)
    sz, bl, b0 = np.concatenate(sizes_all), np.concatenate(black_all), np.concatenate(base_all)
    print(f"\nV (top {a.k} only, same as V): {b0.mean():.4f}  " + "  ".join(f"@{n} {b0[sz == n].mean():.4f}" for n in np.unique(sz)))
    for v in variants:
        print(f"== {v}")
        for w, lst in res[v].items():
            s = np.concatenate(lst)
            dd = s - b0
            lab = "LI alone" if w is None else f"V + {w} LI"
            print(f"  {lab:12s} {s.mean():.4f} ({dd.mean():+.4f} +- {dd.std() / np.sqrt(len(dd)):.4f})  "
                  + "  ".join(f"@{n} {s[sz == n].mean():.4f}" for n in np.unique(sz))
                  + f"  | allB {s[bl == 1].mean():.4f} allW {s[bl == 0].mean():.4f}")
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
