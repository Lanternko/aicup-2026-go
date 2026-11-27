"""E-139 gate: does the opponent-identification model (oppid.py, gate version: classes = non-validation players)
improve the validation score at a test-like share of training opponents?

    python -m task2.oppid_eval --run data/runs/oppid_g --base ens30 [--keep 1,0.75,0.5] [--reps 3]

Each game of a validation question gets: the best matching kept class (cosine of the opponent-side embedding with
the class matrix), that class's rank, and a confidence bucket (cosine level x margin to the runner-up). A table
T[bucket, matched rank, target rank] is cross-fitted over two halves of the validation players (as in valsim.py)
and its log-likelihood ratio is added to the base logp with weight w. ``keep`` drops a random share of the classes
(players) to simulate f ~ 0.8 * keep; the exact-opening fingerprint of valsim.py is run on the same kept players
for comparison and for the combined score.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import evalkit as E
from . import valsim as V

TOPK = 30


def buckets(c1, c2, edges, medges):
    """confidence bucket from best cosine c1 and margin c1 - c2"""
    return np.searchsorted(edges, c1) * (len(medges) + 1) + np.searchsorted(medges, c1 - c2)


def adjust(bk, mr, owner, truth, half, nq, nb, minb=0):
    """minb: only games whose bucket index >= minb (and matched) contribute"""
    A = np.zeros((nq, 10))
    for h in (0, 1):
        fit = half[owner] != h
        T = np.ones((nb, 10, 10))
        np.add.at(T, (bk[fit], mr[fit], truth[owner][fit]), 1)
        T = np.log(T / T.sum(2, keepdims=True) * 10)
        app = (half[owner] == h) & (bk >= minb) & (bk < nb - 1)
        np.add.at(A, owner[app], T[bk[app], mr[app]])
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="data/runs/oppid_g")
    ap.add_argument("--base", default="ens30")
    ap.add_argument("--keep", default="1,0.75,0.5")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ws", default="0.3,0.5,0.7,1.0")
    ap.add_argument("--minlev", type=int, default=0, help="only cosine levels >= this contribute (0..3)")
    ap.add_argument("--wf", type=float, default=0.3, help="fingerprint weight (valsim)")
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
    assert crank.min() >= 0 and crank.max() <= 9

    # seq player index -> player_id string (rows of task2_player.npy follow evalkit.load_train order)
    g = E.load_train()
    pid_all = g.meta["player_id"].to_numpy()
    assert len(pid_all) == (pl >= 0).sum(), (len(pid_all), (pl >= 0).sum())
    cls_pid = pid_all[first[cls]]

    def topk(name, rows_wanted):
        z = np.load(run / f"pred_{name}.npz")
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

    ti, ts, ok = topk("valq_opp", vrows)
    # held-out games of class players (own side): closed-set accuracy and the cosine scale of a true match
    hi, hs, _ = topk("ho", cz["ho"])
    hit = hi[:, 0] == cz["ho_lab"]
    print(f"held-out closed-set top1 {hit.mean():.4f}  top5 {(hi[:, :5] == cz['ho_lab'][:, None]).any(1).mean():.4f}"
          f"  ({len(hit)} games, {len(cls)} classes)")
    edges = np.quantile(hs[hit, 0], [0.1, 0.35, 0.7])
    medges = np.quantile((hs[:, 0] - hs[:, 1])[hit], [0.2, 0.6])
    nb = (len(edges) + 1) * (len(medges) + 1) + 1
    print("cosine edges", edges.round(3), "margin edges", medges.round(3))
    for lo in edges:
        m = hs[:, 0] >= lo
        print(f"  held-out: cos >= {lo:.3f}: share {m.mean():.3f} precision {hit[m].mean():.3f};"
              f"  val question games above: {(ts[:, 0] >= lo).mean():.3f}")

    def match(kept):
        """best and runner-up kept class among the top-K per game -> (bucket, matched rank)"""
        km = kept[ti]
        j1 = km.argmax(1)
        has = km.any(1) & ok
        km2 = km.copy()
        km2[np.arange(len(km)), j1] = False
        j2 = km2.argmax(1)
        r = np.arange(len(km))
        c1 = ts[r, j1]
        c2 = np.where(km2.any(1), ts[r, j2], ts[:, -1])
        bk = np.where(has, buckets(c1, c2, edges, medges), nb - 1)
        return bk, np.where(has, crank[ti[r, j1]], 0)

    own, opp, val, truth2, rows, owner2, players, nq = V.load()
    assert (truth2 == truth).all()
    fp = V.Fingerprint(own, val)
    Oq, cq = opp[V.OC].to_numpy()[rows], opp.color.to_numpy()[rows]
    up = np.unique(players)
    half = dict(zip(up, np.random.default_rng(123).permutation(len(up)) % 2))
    half = np.array([half[p] for p in players])
    L = np.load(f"data/task2_probs/{a.base}_val.npz")["logp"]
    ws = [float(x) for x in a.ws.split(",")]
    s0 = V.score(L, truth)
    print(f"\nbase {a.base}: {s0.mean():.4f}   ({len(truth)} questions)")
    tp = set(fp.train_players)
    in_fp = np.array([p in tp for p in cls_pid])
    print(f"classes {len(cls)}, of which in the fingerprint pool {in_fp.sum()} (pool {len(tp)})")
    for k in [float(x) for x in a.keep.split(",")]:
        reps = 1 if k >= 1 else a.reps
        res = {}
        for r in range(reps):
            rng = np.random.default_rng(1000 + r)
            kp = np.array(fp.train_players) if k >= 1 else rng.choice(fp.train_players, int(round(k * len(tp))), replace=False)
            kset = set(kp.tolist())
            kept = np.array([p in kset for p in cls_pid]) | (~in_fp & (rng.random(len(cls)) < k))
            bk, mr = match(kept)
            A = adjust(bk, mr, owner, truth, half, len(truth), nb, a.minlev * (len(medges) + 1))
            lev, fmr = fp.matches(fp.index(kp), Oq, cq)
            F = V.adjust(lev, fmr, owner2, truth, half, len(truth))
            res.setdefault("fp", []).append(V.score(L + a.wf * F, truth))
            for w in ws:
                res.setdefault(f"id w{w}", []).append(V.score(L + w * A, truth))
                res.setdefault(f"id w{w}+fp", []).append(V.score(L + w * A + a.wf * F, truth))
            if r == 0:
                conf = bk < nb - 1 - (len(medges) + 1) * 0  # all matched
                top = bk >= (len(edges)) * (len(medges) + 1)
                top &= bk < nb - 1
                print(f"\nkeep {k:.2f} (f~{0.8 * k:.2f}): games in top cosine bucket {top.mean():.3f};"
                      f" |matched rank - target| <= 1 there: {(np.abs(mr - truth[owner]) <= 1)[top].mean():.3f}"
                      f" (all games {(np.abs(mr - truth[owner]) <= 1)[conf].mean():.3f}); fingerprint matched {(lev >= 0).mean():.3f}")
        fpm = np.mean(res["fp"], 0)
        for name, v in res.items():
            m = np.mean(v, 0)
            d0, d1 = m - s0, m - fpm
            print(f"  {name:14s} {m.mean():.4f}  vs base {d0.mean():+.4f} ± {V.boot_se(d0, players):.4f}"
                  f"  vs fp {d1.mean():+.4f} ± {V.boot_se(d1, players):.4f}"
                  f"   N5/10/15/20: " + " ".join(f"{d0[nq == n].mean():+.4f}" for n in (5, 10, 15, 20)))


if __name__ == "__main__":
    main()
