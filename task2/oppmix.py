"""E-143: opponent identification scored as a mixture over all classes instead of the top-1 bucket table (oppid_eval).

    python -m task2.oppmix [--run data/runs/oppid_g] [--base ens30] [--keep 1,0.75,0.5]

Per game: posterior over the kept classes plus "unknown", softmax of [s * cos_c, b]. Summed by class rank it gives
q[r] (10 numbers) and q_unk. Evidence for target rank t: log(sum_r q[r] * R[t, r] + q_unk), R[t, r] =
P(opponent rank r | target t) / P(r), estimated from the top-cosine-bucket games of the other half of the validation
players (cross-fitted, like oppid_eval). s and b are picked on the fitting half too. Every game contributes, the
low-confidence ones little, so no cosine cut-off is needed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import valsim as V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="data/runs/oppid_g")
    ap.add_argument("--base", default="ens30")
    ap.add_argument("--keep", default="1,0.75,0.5")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ws", default="0.3,0.5,1.0")
    a = ap.parse_args()
    run = Path(a.run)
    s = np.load("data/seq/task2_seq.npz")
    pl = np.load("data/seq/task2_player.npy")
    label, vrows, owner, truth = s["label"], s["val_rows"], s["val_owner"], s["val_truth"]
    cz = np.load(run / "classes.npz")
    W, cls = cz["W"].astype(np.float32), cz["cls_players"]
    first = np.full(pl.max() + 1, -1)
    first[pl[pl >= 0][::-1]] = np.flatnonzero(pl >= 0)[::-1]
    crank = label[first[cls]].astype(np.int64)
    z = np.load(run / "pred_valq_opp.npz")
    pos = {r: i for i, r in enumerate(z["rows"])}
    e = z["emb"].astype(np.float32)
    nrm = np.linalg.norm(e, axis=1, keepdims=True)
    S = (e / np.maximum(nrm, 1e-6)) @ W.T  # unique rows x classes
    gi = np.array([pos[r] for r in vrows])
    okg = (nrm[:, 0] > 1e-6)[gi]
    zh = np.load(run / "pred_ho.npz")
    eh = zh["emb"].astype(np.float32)
    Sh = (eh / np.maximum(np.linalg.norm(eh, axis=1, keepdims=True), 1e-6)) @ W.T
    top_edge = np.quantile(Sh.max(1)[Sh.argmax(1) == cz["ho_lab"]], 0.7)
    print(f"classes {len(cls)}; top-bucket cosine edge {top_edge:.3f}")

    _, _, _, _, _, _, players, nq = V.load()
    up = np.unique(players)
    half = dict(zip(up, np.random.default_rng(123).permutation(len(up)) % 2))
    half = np.array([half[p] for p in players])
    L = np.load(f"data/task2_probs/{a.base}_val.npz")["logp"]
    Q = len(truth)
    s0 = V.score(L, truth)
    print(f"base {a.base}: {s0.mean():.4f}")
    ws = [float(x) for x in a.ws.split(",")]
    grid = [(sc, b) for sc in (20.0, 30.0, 45.0) for b in (6.0, 9.0, 12.0, 15.0, 18.0)]
    onehot = np.eye(10, dtype=np.float32)[crank]  # classes x 10
    hg = half[owner]

    for k in [float(x) for x in a.keep.split(",")]:
        reps = 1 if k >= 1 else a.reps
        out = {w: [] for w in ws}
        picks = []
        for r in range(reps):
            rng = np.random.default_rng(1000 + r)
            kept = np.ones(len(cls), bool) if k >= 1 else rng.random(len(cls)) < k
            Sk = np.where(kept[None, :], S, -9.0)
            c1 = Sk.max(1)[gi]
            r1 = crank[Sk.argmax(1)][gi]
            topb = (c1 >= top_edge) & okg
            ev = {}
            for sc, b in grid:
                lg = sc * Sk
                m = np.maximum(lg.max(1, keepdims=True), b)
                p = np.exp(lg - m)
                pu = np.exp(b - m[:, 0])
                den = p.sum(1) + pu
                ev[(sc, b)] = ((p @ onehot) / den[:, None])[gi], (pu / den)[gi]
            A = {w: np.zeros((Q, 10)) for w in ws}
            for h in (0, 1):
                fit, app = hg != h, hg == h
                C = np.ones((10, 10))
                np.add.at(C, (truth[owner][fit & topb], r1[fit & topb]), 1)
                Pr_t = C / C.sum(1, keepdims=True)
                R = Pr_t / (C.sum(0) / C.sum())[None, :]  # [t, r]
                best, bl = None, -1e18
                for key, (q, qu) in ev.items():  # pick s, b by the fitting half's likelihood of the true rank
                    lik = np.log(q[fit] @ R.T + qu[fit, None] + 1e-9)
                    lik = lik * okg[fit, None]
                    ll = (lik[np.arange(fit.sum()), truth[owner][fit]] - np.log(np.exp(lik).mean(1))).sum()
                    if ll > bl:
                        best, bl = key, ll
                picks.append(best)
                q, qu = ev[best]
                lik = np.log(q[app] @ R.T + qu[app, None] + 1e-9) * okg[app, None]
                for w in ws:
                    np.add.at(A[w], owner[app], lik)
            for w in ws:
                out[w].append(V.score(L + w * A[w], truth))
        print(f"\nkeep {k:.2f} (f~{0.8 * k:.2f}); picked (s, b): {sorted(set(picks))}")
        for w in ws:
            d = np.mean(out[w], 0) - s0
            print(f"  mixture w{w}: {d.mean():+.4f} ± {V.boot_se(d, players):.4f}   N5/10/15/20: "
                  + " ".join(f"{d[nq == n].mean():+.4f}" for n in (5, 10, 15, 20)))


if __name__ == "__main__":
    main()
