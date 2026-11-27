"""E-139: add the opponent-identification evidence to the test log-probs.

    python -m task2.oppid_test --gate data/runs/oppid_g --run data/runs/oppid_f --base ens30_opp --out ens30_oppid

The table T[bucket, matched rank, target rank] is fitted on the validation questions with the gate model
(classes = non-validation players), dropping a share of the classes so the share of training opponents is
test-like (keep 0.75 for public, f ~ 0.60; keep 0.5 for private, f ~ 0.40; averaged over ``reps`` draws).
It is applied to the test games' opponent-side embeddings from ``run`` (all its classes kept). Only games
whose best cosine is at or above cosine level ``minlev`` contribute (oppid_eval.py). Writes
data/task2_probs/<out>_{val,public,private}.npz for emprior.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .oppid_eval import TOPK, buckets

KEEP = {"public": 0.75, "private": 0.5}


def load_run(run):
    cz = np.load(Path(run) / "classes.npz")
    return cz["W"].astype(np.float32), cz["cls_players"], cz


def topk(run, name, rows_wanted, W):
    z = np.load(Path(run) / f"pred_{name}.npz")
    pos = {r: i for i, r in enumerate(z["rows"])}
    e = z["emb"].astype(np.float32)[[pos[r] for r in rows_wanted]]
    n = np.linalg.norm(e, axis=1, keepdims=True)
    e = e / np.maximum(n, 1e-6)
    ti = np.zeros((len(e), TOPK), np.int32)
    ts = np.zeros((len(e), TOPK), np.float32)
    for i in range(0, len(e), 4096):
        sim = e[i:i + 4096] @ W.T
        ix = np.argpartition(-sim, TOPK, axis=1)[:, :TOPK]
        sv = np.take_along_axis(sim, ix, 1)
        o = np.argsort(-sv, axis=1)
        ti[i:i + 4096] = np.take_along_axis(ix, o, 1)
        ts[i:i + 4096] = np.take_along_axis(sv, o, 1)
    return ti, ts, n[:, 0] > 1e-6


def match(ti, ts, ok, kept, crank, edges, medges, nb):
    km = kept[ti]
    j1 = km.argmax(1)
    has = km.any(1) & ok
    km2 = km.copy()
    r = np.arange(len(km))
    km2[r, j1] = False
    j2 = km2.argmax(1)
    c1 = ts[r, j1]
    c2 = np.where(km2.any(1), ts[r, j2], ts[:, -1])
    return np.where(has, buckets(c1, c2, edges, medges), nb - 1), np.where(has, crank[ti[r, j1]], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="data/runs/oppid_g")
    ap.add_argument("--run", default="data/runs/oppid_f")
    ap.add_argument("--base", default="ens30_opp")
    ap.add_argument("--out", default="ens30_oppid")
    ap.add_argument("--w", type=float, default=0.3)
    ap.add_argument("--minlev", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    s = np.load("data/seq/task2_seq.npz")
    pl = np.load("data/seq/task2_player.npy")
    label, group, towner = s["label"], s["group"], s["test_owner"]
    vrows, owner, truth = s["val_rows"], s["val_owner"], s["val_truth"]
    first = np.full(pl.max() + 1, -1)
    first[pl[pl >= 0][::-1]] = np.flatnonzero(pl >= 0)[::-1]

    Wg, clsg, czg = load_run(a.gate)
    crg = label[first[clsg]]
    hi, hs, _ = topk(a.gate, "ho", czg["ho"], Wg)
    hit = hi[:, 0] == czg["ho_lab"]
    edges = np.quantile(hs[hit, 0], [0.1, 0.35, 0.7])
    medges = np.quantile((hs[:, 0] - hs[:, 1])[hit], [0.2, 0.6])
    nm = len(medges) + 1
    nb = (len(edges) + 1) * nm + 1
    minb = a.minlev * nm
    print("cosine edges", edges.round(3), "margin edges", medges.round(3))
    vi, vs, vok = topk(a.gate, "valq_opp", vrows, Wg)

    def table(keep, fit=None):
        T = np.zeros((nb, 10, 10))
        for r in range(a.reps if keep < 1 else 1):
            kept = np.random.default_rng(1000 + r).random(len(clsg)) < keep
            bk, mr = match(vi, vs, vok, kept, crg, edges, medges, nb)
            m = np.ones(len(bk), bool) if fit is None else fit
            np.add.at(T, (bk[m], mr[m], truth[owner][m]), 1.0 / (a.reps if keep < 1 else 1))
        T += 1
        return np.log(T / T.sum(2, keepdims=True) * 10)

    def apply(T, bk, mr, own_, nq, sel=None):
        A = np.zeros((nq, 10))
        m = (bk >= minb) & (bk < nb - 1)
        if sel is not None:
            m &= sel
        np.add.at(A, own_[m], T[bk[m], mr[m]])
        return A, m

    W, cls, _ = load_run(a.run)
    cr = label[first[cls]]
    all_kept = np.ones(len(cls), bool)
    P = Path("data/task2_probs")
    for sp, gi in (("public", 2), ("private", 3)):
        z = np.load(P / f"{a.base}_{sp}.npz")
        rows = np.flatnonzero(group == gi)
        ti, ts, ok = topk(a.run, "test_opp", rows, W)
        bk, mr = match(ti, ts, ok, all_kept, cr, edges, medges, nb)
        A, m = apply(table(KEEP[sp]), bk, mr, towner[rows], len(z["logp"]))
        L = z["logp"] + a.w * A
        ch = (L.argmax(1) != z["logp"].argmax(1)).sum()
        print(f"{sp}: games used {m.mean():.3f} (top cosine level {(bk >= len(edges) * nm)[bk < nb - 1].sum() / len(bk):.3f});"
              f" questions with evidence {(np.bincount(towner[rows][m], minlength=len(L)) > 0).mean():.3f}; argmax changed {ch}")
        np.savez(P / f"{a.out}_{sp}.npz", logp=L.astype(np.float32), qids=z["qids"])
    # validation: cross-fitted over halves of the questions' players is not needed here (emprior only fits a
    # temperature on it); use a two-fold split over questions at keep 0.75
    Lv = np.load(P / f"{a.base}_val.npz")["logp"]
    half = np.random.default_rng(123).permutation(len(truth)) % 2
    kept = np.random.default_rng(1000).random(len(clsg)) < 0.75
    bk, mr = match(vi, vs, vok, kept, crg, edges, medges, nb)
    Av = np.zeros_like(Lv, dtype=np.float64)
    for h in (0, 1):
        T = np.ones((nb, 10, 10))
        f = half[owner] != h
        np.add.at(T, (bk[f], mr[f], truth[owner][f]), 1)
        T = np.log(T / T.sum(2, keepdims=True) * 10)
        Av += apply(T, bk, mr, owner, len(truth), half[owner] == h)[0]
    np.savez(P / f"{a.out}_val.npz", logp=(Lv + a.w * Av).astype(np.float32))
    print(f"val argmax acc base {(Lv.argmax(1) == truth).mean():.4f} -> {((Lv + a.w * Av).argmax(1) == truth).mean():.4f}")


if __name__ == "__main__":
    main()
