"""Stage-2 Question-Level Listwise Softmax Ranker on top of verify2 Stage-1 HGB (Track 4).

    python -m task1.qrank --kgid runs/seqagg_fox44kavg3/emb.npz --jos

Fixes two structural limitations of verify2.py:
  1. verify2 trains a per-game binary HGB classifier on random negatives and blindly sums raw logits
     across the 1/2/3/5 games of a question.
  2. Since t1_13 turned off --fuse, verify2 never computes question-level prototype cosines
     normalize(mean(q_emb)) @ C_mean.T or question-level summed log Bayes factors.

Stage-2 fits a strictly convex L2-regularized Listwise Softmax Cross-Entropy ranker over all 600
candidates simultaneously (using 4-fold OOF Stage-1 logits on the 16 simulated folds), evaluated
paired against the exact Stage-1 baseline across H1, H1-7, publ, and priv.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.optimize import minimize

from . import candloo as CL
from . import eval2 as V
from . import evalkit as E
from . import kgf1
from . import verify2 as T
from .fp2 import log_softmax
from .probedev import FOLD_SEEDS


def _z(S: np.ndarray) -> np.ndarray:
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)


def _rank_frac(S: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(-S, 1), 1).astype(np.float32) / S.shape[1]


def _q_agg(lg: np.ndarray, qo: np.ndarray, nq: int):
    nc = lg.shape[1]
    cnt = np.bincount(qo, minlength=nq).astype(np.float32)[:, None]
    s = np.zeros((nq, nc), np.float32)
    mx = np.full((nq, nc), -1e9, np.float32)
    mn = np.full((nq, nc), 1e9, np.float32)
    np.add.at(s, qo, lg)
    np.maximum.at(mx, qo, lg)
    np.minimum.at(mn, qo, lg)
    return s, s / np.maximum(cnt, 1.0), mx, mn


def q_features(f: E.Fold, lg: np.ndarray, vc: np.ndarray, vq: np.ndarray,
               own: T.Emb, kg, e2: T.Emb, jos=None) -> tuple[np.ndarray, list[str]]:
    """Build [nq, nc, D] question-level features for listwise softmax ranking."""
    nq, nc = len(f.question_ids), len(f.cand_ids)
    qo = f.query_owner
    lg_sum, lg_mean, lg_max, lg_min = _q_agg(lg.astype(np.float32), qo, nq)

    # Sum of per-game log_softmax over the 600 candidates (outlier-robust probabilistic pooling)
    lsm05 = np.zeros((nq, nc), np.float32)
    lsm10 = np.zeros((nq, nc), np.float32)
    lsm20 = np.zeros((nq, nc), np.float32)
    np.add.at(lsm05, qo, log_softmax(lg, 0.5).astype(np.float32))
    np.add.at(lsm10, qo, log_softmax(lg, 1.0).astype(np.float32))
    np.add.at(lsm20, qo, log_softmax(lg, 2.0).astype(np.float32))

    # Question-level prototype cosines: normalize(mean(q_emb)) @ normalize(mean(c_emb)).T
    S_e2 = T.emb_scores(f, e2).astype(np.float32)
    S_e1 = T.emb_scores(f, own).astype(np.float32)
    S_kg = V.scores(f, kg(f.cand), kg(f.query), "mean").astype(np.float32)
    S_lda = V.scores(f, vc, vq, "mean").astype(np.float32)
    lsm_e2 = log_softmax(S_e2, 0.05).astype(np.float32)
    lsm_e1 = log_softmax(S_e1, 0.05).astype(np.float32)

    cols = [
        ("lg_sum", lg_sum),
        ("lg_mean", lg_mean),
        ("lg_max", lg_max),
        ("lg_min", lg_min),
        ("z_lg_sum", _z(lg_sum)),
        ("rk_lg_sum", _rank_frac(lg_sum)),
        ("lsm05", lsm05),
        ("lsm10", lsm10),
        ("lsm20", lsm20),
        ("z_lsm10", _z(lsm10)),
        ("S_e2", S_e2),
        ("z_S_e2", _z(S_e2)),
        ("lsm_e2", lsm_e2),
        ("S_e1", S_e1),
        ("z_S_e1", _z(S_e1)),
        ("lsm_e1", lsm_e1),
        ("S_kg", S_kg),
        ("z_S_kg", _z(S_kg)),
        ("S_lda", S_lda),
        ("z_S_lda", _z(S_lda)),
    ]

    J0_q = None
    if jos is not None:
        jcols = jos.cols(f)  # per spec: [J, z, rank, N]
        for si in range(len(jos.specs)):
            Jg = jcols[si * 4].astype(np.float32)
            Jq = np.zeros((nq, nc), np.float32)
            np.add.at(Jq, qo, Jg)
            cols += [(f"jos{si}_q", Jq), (f"z_jos{si}_q", _z(Jq))]
            if si == 0:
                J0_q = Jq

    # Question-context interactions: 1-game vs multi-game, all-white vs black
    sz = f.sizes.astype(np.float32)[:, None]
    is_1g = (sz == 1.0).astype(np.float32)
    q_blk = np.zeros(nq, np.float32)
    np.add.at(q_blk, qo, (f.query.meta.color.to_numpy() == "B").astype(np.float32))
    is_allw = ((q_blk / np.maximum(sz[:, 0], 1.0)) == 0.0).astype(np.float32)[:, None]

    cols += [
        ("1g_x_lg_sum", is_1g * lg_sum),
        ("1g_x_lsm10", is_1g * lsm10),
        ("1g_x_lsm_e2", is_1g * lsm_e2),
        ("1g_x_S_e2", is_1g * S_e2),
        ("w_x_lg_sum", is_allw * lg_sum),
        ("w_x_lsm10", is_allw * lsm10),
        ("w_x_lsm_e2", is_allw * lsm_e2),
    ]
    if J0_q is not None:
        cols += [("1g_x_jos0", is_1g * J0_q), ("w_x_jos0", is_allw * J0_q)]

    names = [c[0] for c in cols]
    X = np.stack([c[1] for c in cols], axis=-1).astype(np.float32)
    return X, names


def fit_listwise(X_list: list[np.ndarray], y_list: list[np.ndarray], lam: float = 1e-2):
    """Fit strictly convex L2-regularized listwise softmax ranker over all 600 candidates."""
    X = np.concatenate(X_list, axis=0).astype(np.float64)  # [N, C, D]
    y = np.concatenate(y_list, axis=0).astype(np.int64)    # [N]
    N, C, D = X.shape
    # Standardize features across the training set (for well-conditioned L-BFGS)
    mu = X.mean(axis=(0, 1))
    sd = X.std(axis=(0, 1)) + 1e-6
    Xn = (X - mu) / sd
    row_idx = np.arange(N)
    Xy = Xn[row_idx, y]  # [N, D]

    def loss_grad(w):
        S = np.tensordot(Xn, w, axes=([-1], [0]))  # [N, C]
        S -= S.max(axis=1, keepdims=True)
        eS = np.exp(S)
        P = eS / eS.sum(axis=1, keepdims=True)
        loss = -np.log(P[row_idx, y] + 1e-12).mean() + 0.5 * lam * float(w @ w)
        # grad = mean_q (sum_c P_{q,c} X_{q,c} - X_{q, y_q}) + lam * w
        exp_X = np.einsum("nc,ncd->nd", P, Xn)
        grad = (exp_X - Xy).mean(axis=0) + lam * w
        return loss, grad

    w0 = np.zeros(D, np.float64)
    w0[0] = 1.0  # start from lg_sum
    res = minimize(loss_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-9})
    return res.x, mu, sd, res.fun


def score_listwise(X: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xn = (X.astype(np.float64) - mu) / sd
    return np.tensordot(Xn, w, axes=([-1], [0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kgid", default="runs/seqagg_fox44kavg3/emb.npz")
    ap.add_argument("--trio", default=CL.TRIO)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_avg", type=int, default=1)
    ap.add_argument("--jos", action="store_true")
    ap.add_argument("--lams", type=float, nargs="+", default=[1e-3, 1e-2, 5e-2, 2e-1])
    a = ap.parse_args()
    t0 = time.time()

    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    split = V.get_split(g)
    half_a, _, _ = T.halves(g, split)
    sub = lambda P: g.take(np.flatnonzero(g.meta.player_id.isin(set(P)).to_numpy()))
    gh = sub(np.load("data/kg1/H1_players.npy", allow_pickle=True))

    own = T.Emb(a.trio)
    e2 = T.Emb(a.kgid)
    gh7 = gh.take(np.flatnonzero(np.isin(gh.meta.erow.to_numpy(), np.intersect1d(own.rows, e2.rows))))
    pools = {"H1": [E.build_fold(gh, V.make_split(gh, seed=s, n_folds=1)["folds"][0]) for s in FOLD_SEEDS],
             "H1-7": [CL.loo_fold(gh7, 500 + k) for k in range(a.seeds)]}
    for sp in ("public", "private"):
        c = T.test_fold2(sp).cand
        pools[sp[:4]] = [CL.loo_fold(c, 700 + k) for k in range(a.seeds)]

    kg = kgf1.KG("data/kg1/t1kg_featB.npz")
    model = V.fit_lda(sub(half_a))
    p0 = set(np.load("data/kg1/t1kgx_part0.npz")["erow"].tolist())
    ev = g.meta[g.meta.player_id.isin(set(split["eval_players"]))]
    frac = ev.erow.isin(p0).groupby(ev.player_id).mean()
    gf = sub(frac[frac == 1].index)
    sims = [E.build_fold(gf, V.make_split(gf, seed=6000 + k, n_folds=1)["folds"][0]) for k in range(16)]

    T.REL, T.REL_GROUPS = True, ("rank",)
    jos = None
    if a.jos:
        from .joseki import Jos
        jos = Jos()
        T.JOS = jos

    # Precompute pair_features and LDA projections for sims
    sim_vc = [model(s.cand) for s in sims]
    sim_vq = [model(s.query) for s in sims]
    sim_X = [T.pair_features(s, vc, vq, own, kg, e2) for s, vc, vq in zip(sims, sim_vc, sim_vq)]
    sim_y = [T.labels(s) for s in sims]
    rng = np.random.default_rng(0)
    sim_parts = [T.sample_pairs(X, y, 60, rng) for X, y in zip(sim_X, sim_y)]

    # 4-fold OOF Stage-1 logits on the 16 sims (leak-free Stage-2 training)
    oof_lg = [None] * 16
    for k in range(4):
        val_idx = list(range(k * 4, (k + 1) * 4))
        tr_idx = [i for i in range(16) if i not in val_idx]
        Xtr = np.concatenate([sim_parts[i][0] for i in tr_idx])
        ytr = np.concatenate([sim_parts[i][1] for i in tr_idx])
        clf_k = T.fit_hgb(Xtr, ytr, seed=0)
        for i in val_idx:
            oof_lg[i] = T.game_logits(clf_k, sim_X[i])

    # Full Stage-1 HGB (n_avg seeds) for test pools
    Xall = np.concatenate([p[0] for p in sim_parts])
    yall = np.concatenate([p[1] for p in sim_parts])
    clfs = [T.fit_hgb(Xall, yall, seed=sd) for sd in range(a.n_avg)]
    print(f"Stage-1 HGB (4-fold OOF + {a.n_avg} full) done in {time.time() - t0:.0f}s", flush=True)

    # Build Stage-2 question-level features for sims (OOF) and all 4 pools
    qX_sim, qy_sim, names = [], [], None
    for i, s in enumerate(sims):
        qx, names = q_features(s, oof_lg[i], sim_vc[i], sim_vq[i], own, kg, e2, jos)
        qX_sim.append(qx); qy_sim.append(s.truth)

    pool_qX = {}
    pool_base = {}
    pool_lsm = {}
    for pk, fs in pools.items():
        pool_qX[pk], base_s, lsm_s = [], [], []
        for f in fs:
            vc, vq = model(f.cand), model(f.query)
            Xf = T.pair_features(f, vc, vq, own, kg, e2)
            lg = np.mean([T.game_logits(c, Xf) for c in clfs], axis=0)
            qx, _ = q_features(f, lg, vc, vq, own, kg, e2, jos)
            pool_qX[pk].append(qx)
            base_s.append(CL.per_question(qx[:, :, 0], f))  # lg_sum
            lsm_s.append(CL.per_question(qx[:, :, 7], f))   # lsm10
        pool_base[pk] = np.concatenate(base_s)
        pool_lsm[pk] = np.concatenate(lsm_s)

    # Print baseline and simple lsm10 replacement
    def report(tag, sc_dict):
        parts = []
        d3 = []
        for pk in ("H1", "H1-7", "publ", "priv"):
            d = sc_dict[pk] - pool_base[pk]
            if pk != "H1":
                d3.append(d)
            parts.append(f"{pk} {sc_dict[pk].mean():.4f} ({d.mean():+.4f}+-{d.std()/np.sqrt(len(d)):.4f})")
        d3 = np.concatenate(d3)
        print(f"[{tag:16s}] " + " | ".join(parts) + f" || 3-pool {d3.mean():+.4f}+-{d3.std()/np.sqrt(len(d3)):.4f}", flush=True)

    print("Baseline (lg_sum):", {pk: round(float(pool_base[pk].mean()), 4) for pk in ("H1", "H1-7", "publ", "priv")}, flush=True)
    report("lsm10_only", pool_lsm)

    for lam in a.lams:
        w, mu, sd, tr_loss = fit_listwise(qX_sim, qy_sim, lam=lam)
        sc = {}
        for pk, fs in pools.items():
            sc[pk] = np.concatenate([CL.per_question(score_listwise(qx, w, mu, sd), f)
                                     for qx, f in zip(pool_qX[pk], fs)])
        report(f"qrank_l{lam:g}", sc)
        if lam == a.lams[1]:
            top_w = sorted(zip(names, w), key=lambda x: -abs(x[1]))[:12]
            print("  top weights:", ", ".join(f"{n}:{v:+.3f}" for n, v in top_w), flush=True)

    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
