"""Three cheap CPU checks (Fable consult 9, action 2; E-134).

    python -m task1.cpuchecks [--seeds 3]

1 colour centring: embedding-only scores with one candidate-pool mean ("mean") vs black and white games each minus
  their own colour's candidate mean (eval2 "mean_cc"); slices by the query's colour mix.
  Gate: all-white questions >= +0.005 and overall >= +0.003 (both embeddings judged separately).
2 rank oracle on H1 (runs/diag/S_fold*.npz, V = t1_13 verifier): (i) rank gap of wrong top-1s; (ii) candidates
  restricted to the truth's rank +-0 / +-1. Gate: +-1 < +0.03 -> close the playing-strength line.
3 WCCN fitted on the pool's own 600 candidates x 10 games (within-class covariance, shrunk towards the identity);
  only a prior for transduction. Shrinkage picked on H1, then applied to candloo pub / priv.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from . import eval2 as V
from . import evalkit as E
from . import verify2 as T
from .candloo import loo_fold
from .probedev import FOLD_SEEDS

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
EMBS = {"seq": "runs/seqagg_avg4/emb.npz",
        "trio": "runs/v3bdev/emb.npz,runs/v3bdev_s1/emb.npz,runs/v3bdev_own/emb.npz"}


def per_q(S, f):
    return E.score_top5(E.top5(S), f.truth)


def colour_mix(f):
    qb = (f.query.meta.color.to_numpy() == "B").astype(float)
    frac = np.bincount(f.query_owner, qb, minlength=len(f.truth)) / np.bincount(f.query_owner, minlength=len(f.truth))
    return np.where(frac == 0, "allW", np.where(frac == 1, "allB", "mix"))


def wccn_scores(f, Vc, Vq, alpha):
    mu = Vc.mean(0)
    Xc, Xq = Vc.astype(np.float64) - mu, Vq.astype(np.float64) - mu
    nc = len(f.cand_ids)
    M = V._means(Xc, f.cand_owner, nc)
    R = Xc - M[f.cand_owner]
    Sw = R.T @ R / (len(R) - nc)
    d = Sw.shape[0]
    Sw = (1 - alpha) * Sw + alpha * np.trace(Sw) / d * np.eye(d)
    w, U = np.linalg.eigh(Sw)
    W = U @ np.diag(w ** -0.5) @ U.T
    C = V._norm(V._means(Xc @ W, f.cand_owner, nc))
    Q = V._norm(V._means(Xq @ W, f.query_owner, len(f.truth)))
    return Q @ C.T


def delta(a, b):
    d = a - b
    return f"{d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--diag", default="runs/diag")
    a = ap.parse_args()
    t0 = time.time()
    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    gh = g.take(np.flatnonzero(g.meta.player_id.isin(set(np.load("data/kg1/H1_players.npy", allow_pickle=True)))
                               .to_numpy()))
    pools = {"H1": [E.build_fold(gh, V.make_split(gh, seed=s, n_folds=1)["folds"][0]) for s in FOLD_SEEDS]}
    for sp in ("public", "private"):
        pools[sp[:4]] = [loo_fold(T.test_fold2(sp).cand, 700 + k) for k in range(a.seeds)]
    embs = {k: T.Emb(p) for k, p in EMBS.items()}
    print(f"setup {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ 1 colour centring
    print("\n== 1. colour centring (embedding only): mean -> mean_cc", flush=True)
    for k, fs in pools.items():
        mix = np.concatenate([colour_mix(f) for f in fs])
        for en, e in embs.items():
            b = np.concatenate([per_q(V.scores(f, e(f.cand), e(f.query), "mean"), f) for f in fs])
            c = np.concatenate([per_q(V.scores(f, e(f.cand), e(f.query), "mean_cc"), f) for f in fs])
            sl = "  ".join(f"{m}(n={(mix == m).sum()}) {b[mix == m].mean():.4f}->{delta(c[mix == m], b[mix == m])}"
                           for m in ("allW", "mix", "allB") if (mix == m).any())
            print(f"  {k:4s} {en:4s} {b.mean():.4f} -> {c.mean():.4f} ({delta(c, b)})  | {sl}", flush=True)

    # ------------------------------------------------------------------ 2 rank oracle (H1, V)
    print("\n== 2. rank oracle on H1 (V scores from runs/diag)", flush=True)
    rk = g.meta["rank"].map({r: i for i, r in enumerate(RANKS)}).to_numpy()
    gaps, base, o0, o1 = [], [], [], []
    for i in range(4):
        z = np.load(f"{a.diag}/S_fold{i}.npz")
        S, truth, owner = z["V"].astype(np.float64), z["truth"], z["cand_owner"]
        crank = np.full(owner.max() + 1, -99)
        crank[owner] = rk[z["cand_erow"]]
        tr = crank[truth]
        top1 = S.argmax(1)
        wrong = top1 != truth
        gaps.append((crank[top1] - tr)[wrong])
        sc = lambda M: ((np.argsort(-M, 1)[:, :5] == truth[:, None]) * np.exp(-np.arange(5))).sum(1)
        base.append(sc(S))
        gap = np.abs(crank[None, :] - tr[:, None])
        o0.append(sc(np.where(gap == 0, S, -1e9)))
        o1.append(sc(np.where(gap <= 1, S, -1e9)))
    gaps, base, o0, o1 = map(np.concatenate, (gaps, base, o0, o1))
    vals, cnt = np.unique(gaps, return_counts=True)
    print(f"  wrong top-1s: {len(gaps)}; |gap| 0 {np.mean(gaps == 0):.3f}  1 {np.mean(np.abs(gaps) == 1):.3f}  "
          f"2 {np.mean(np.abs(gaps) == 2):.3f}  >=3 {np.mean(np.abs(gaps) >= 3):.3f}")
    print("  gap (top-1 minus truth): " + " ".join(f"{v:+d}:{c}" for v, c in zip(vals, cnt)))
    print(f"  base {base.mean():.4f}  oracle same rank {o0.mean():.4f} ({delta(o0, base)})  "
          f"oracle +-1 {o1.mean():.4f} ({delta(o1, base)})", flush=True)

    # ------------------------------------------------------------------ 3 candidate self-fit WCCN
    print("\n== 3. WCCN fitted on the pool's own candidates", flush=True)
    alphas = [0.05, 0.1, 0.2, 0.4, 0.7]
    for en, e in embs.items():
        res = {}
        for k, fs in pools.items():
            b = np.concatenate([per_q(V.scores(f, e(f.cand), e(f.query), "mean"), f) for f in fs])
            res[k] = {al: np.concatenate([per_q(wccn_scores(f, e(f.cand), e(f.query), al), f) for f in fs]) - b
                      for al in alphas}
            print(f"  {en:4s} {k:4s} base {b.mean():.4f}  " + "  ".join(
                f"a{al} {d.mean():+.4f}+-{d.std() / np.sqrt(len(d)):.4f}" for al, d in res[k].items()), flush=True)
        best = max(alphas, key=lambda al: res["H1"][al].mean())
        print(f"  {en:4s} picked on H1: alpha {best} -> " + "  ".join(
            f"{k} {res[k][best].mean():+.4f}" for k in res), flush=True)
    print(f"\ndone ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
