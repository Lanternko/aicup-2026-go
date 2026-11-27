"""Build & validate t2_32 (and subsequent v4 submissions) via strict 5-fold player-grouped CV:
  - Combines ALL available 3-trunk v3/v4 neural ensembles (ens6_v3 + fp_v3 + ogf_v3 + v4_noH + t2_28 anchor).
  - Adds FIXED Bayes-Likelihood P(o | s, y) Two-Trunk Win-Conditioned Reverse Search (zs5 + fp_zs3,
    R1(6.0/0.5) + R2(6.8/0.5), column-normalized per y so ZERO val hit-rate prior bias!).
  - Uses exact t2_28-verified EM prior (joint=True, est=smooth, lam=1.0).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from task2 import evalkit as E
from task2.baseline import OUT_DIR, PROBS_DIR, validate
from task2.emprior import adjust, em_smooth, fit_T, norm

ADJ = float(np.exp(-1.0))
M = np.zeros((10, 10), np.float64)
for _i in range(10):
    M[_i, _i] = 1.0
    if _i > 0:
        M[_i, _i - 1] = ADJ
    if _i < 9:
        M[_i, _i + 1] = ADJ


def score_lp(lp: np.ndarray, y: np.ndarray):
    ln = norm(lp.astype(np.float64))
    p = np.exp(ln)
    pred = (p @ M).argmax(1)
    return float(M[y, pred].mean()), float((pred == y).mean()), float(-ln[np.arange(len(y)), y].mean()), pred


def load_ens(path: str):
    z = np.load(path)
    return z["val_logp"].astype(np.float64), z["public_logp"].astype(np.float64), z["private_logp"].astype(np.float64)


def build_rev_states(hits: dict, wr_b_fin: np.ndarray, zth: float, dmth: float):
    q = hits["q_idx"].astype(np.int64)
    z1, z2 = hits["z1"].astype(np.float64), hits["z2"].astype(np.float64)
    m = (z1 >= zth) & ((z1 - z2) >= dmth)
    qm = q[m]
    ork = hits["owner_rank"][m].astype(np.int64)
    hd = hits["hd"][m].astype(np.int64)
    ob = hits["black"][m].astype(bool)
    grow = hits["game_row"][m].astype(np.int64)
    hst = np.where(hd == 0, 0, np.where(ob, 1, 2))
    w_b = wr_b_fin[grow]
    test_wr = np.where(ob, 1.0 - w_b, w_b)
    test_won = (test_wr > 0.5).astype(np.int64)
    st6 = hst * 2 + test_won
    w = np.clip(z1[m] - (zth - 0.5), 0.2, 4.0)
    return qm, ork, st6, w


def rev_likelihood_fixed(qm_va, om_va, st_va, w_va, y_tr, tr_idx,
                         qm_ap, om_ap, st_ap, w_ap, nq_ap, damp="log1p"):
    """EXACT Bayes Likelihood log P(o | s, y):
    1. Equal per-question hit weighting so hyper-active val players cannot dominate.
    2. Normalize over owner_rank o (axis=1) for EVERY (s, y) so sum_o P(o | s, y) == 1.0!
       Guarantees ZERO leakage of val's non-uniform hit-rate prior P(y | hit) or P(s | y)!
    """
    tr_mask = np.isin(qm_va, tr_idx)
    q_cnt = np.bincount(qm_va[tr_mask], minlength=4000).astype(np.float64)
    w_bal = w_va[tr_mask] / np.maximum(q_cnt[qm_va[tr_mask]], 1.0)
    T = np.full((6, 10, 10), 0.05, np.float64)
    np.add.at(T, (st_va[tr_mask], om_va[tr_mask], y_tr[qm_va[tr_mask]]), w_bal)

    T_hd = np.zeros((3, 10, 10), np.float64)
    for h in range(3):
        T_hd[h] = 0.5 * (T[2 * h] + T[2 * h + 1])
    T_glob = T.mean(0)
    P = np.zeros_like(T)
    for s in range(6):
        P[s] = T[s] + 0.35 * T_hd[s // 2] + 0.15 * T_glob
    logL = np.log(P / P.sum(axis=1, keepdims=True))  # [6, 10, 10]

    ll = np.zeros((nq_ap, 10), np.float64)
    ws = np.zeros(nq_ap, np.float64)
    np.add.at(ll, qm_ap, logL[st_ap, om_ap] * w_ap[:, None])
    np.add.at(ws, qm_ap, w_ap)
    fac = np.where(ws > 0, (np.log1p(ws) if damp == "log1p" else np.sqrt(ws)) / np.maximum(ws, 1e-8), 0.0)
    ll *= fac[:, None]
    ll -= ll.mean(1, keepdims=True)
    return ll, ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="t2_32_v3_3trunk_revfix")
    ap.add_argument("--rev_scale", type=float, default=0.80, help="conservative damping multiplier on OOF optimal rev weight (e.g. 0.75-1.0)")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    meta = np.load("data/results/val_meta.npz")
    y, sz, q_pl = meta["val_truth"].astype(int), meta["val_sizes"].astype(int), meta["val_q_player"].astype(np.int64)
    wr_b_fin = np.load("data/results/winlead_k8.npz")["wr_b"][:, -1].astype(np.float32)

    # Load all available neural ensembles
    avail = {}
    avail["t2_28"] = (
        np.load("data/task2_probs/mega_ens6_val.npz")["logp"].astype(np.float64),
        np.load("data/task2_probs/mega_ens6_public.npz")["logp"].astype(np.float64),
        np.load("data/task2_probs/mega_ens6_private.npz")["logp"].astype(np.float64),
    )
    cand_files = [
        ("v3_att128",      "data/task2_probs/v3_att100_d128_ens.npz"),
        ("v3_pair128",     "data/task2_probs/v3_pair100_d128_ens.npz"),
        ("v3_att256",      "data/task2_probs/v3_att100_d256_ens.npz"),
        ("v3_pairmix256",  "data/task2_probs/v3_pairmix_d256_ens.npz"),
        ("v3_attmix256",   "data/task2_probs/v3_attmix_d256_ens.npz"),
        ("fp_v3_att256",   "data/task2_probs/fp_v3_att100_d256_ens.npz"),
        ("fp_v3_pmix256",  "data/task2_probs/fp_v3_pairmix_d256_ens.npz"),
        ("ogf_v3_att256",  "data/task2_probs/ogf_v3_att100_d256_ens.npz"),
        ("ogf_v3_pmix256", "data/task2_probs/ogf_v3_pairmix_d256_ens.npz"),
        ("v4_noH_pmix256", "data/task2_probs/v4_noH_pairmix_d256_ens.npz"),
    ]
    for k, fn in cand_files:
        if Path(fn).exists():
            avail[k] = load_ens(fn)

    print("=== Individual Models (Val) ===")
    for k, (va, _, _) in avail.items():
        sc, ex, nl, _ = score_lp(va, y)
        print(f"  {k:16s}: val={sc:.4f} ex={ex:.4f} nll={nl:.4f}")

    # Build balanced 3-trunk probability blend!
    def build_weights():
        w = {}
        # Trunk 1: kgid1 (ens6_v3) ~ 50%
        t1_keys = [k for k in ["v3_att128", "v3_pair128", "v3_att256", "v3_pairmix256", "v3_attmix256"] if k in avail]
        t1_raw = {"v3_att128": 0.06, "v3_pair128": 0.08, "v3_att256": 0.10, "v3_pairmix256": 0.16, "v3_attmix256": 0.12}
        s1 = sum(t1_raw[k] for k in t1_keys)
        for k in t1_keys:
            w[k] = 0.50 * t1_raw[k] / s1
        # Trunk 2: kgid_foxpol (fp_v3) ~ 22%
        t2_keys = [k for k in ["fp_v3_att256", "fp_v3_pmix256"] if k in avail]
        for k in t2_keys:
            w[k] = 0.22 / len(t2_keys)
        # Trunk 3: oppid_g (ogf_v3) ~ 15%
        t3_keys = [k for k in ["ogf_v3_att256", "ogf_v3_pmix256"] if k in avail]
        if t3_keys:
            for k in t3_keys:
                w[k] = 0.15 / len(t3_keys)
        if "v4_noH_pmix256" in avail:
            w["v4_noH_pmix256"] = 0.15
            w["t2_28"] = 0.08 if t3_keys else 0.23
            # rescale trunk 1 to keep sum = 1.0
            for k in t1_keys:
                w[k] *= 0.80  # 0.40 total on ens6_v3 + 0.15 on v4_noH = 0.55 on kgid1!
        else:
            w["t2_28"] = 0.13 if t3_keys else 0.28
        tot = sum(w.values())
        return {k: v / tot for k, v in w.items()}

    wd = build_weights()
    print("\n3-Trunk Neural Weights:", {k: round(v, 3) for k, v in wd.items()})
    base_va = np.log(sum(w * np.exp(norm(avail[k][0])) for k, w in wd.items()) + 1e-12)
    base_pu = np.log(sum(w * np.exp(norm(avail[k][1])) for k, w in wd.items()) + 1e-12)
    base_pr = np.log(sum(w * np.exp(norm(avail[k][2])) for k, w in wd.items()) + 1e-12)
    sc0, ex0, nl0, _ = score_lp(base_va, y)
    byN0 = " ".join(f"N{n}:{score_lp(base_va[sz==n], y[sz==n])[0]:.4f}" for n in (5, 10, 15, 20))
    print(f"3-Trunk Neural Base: val={sc0:.4f} ex={ex0:.4f} nll={nl0:.4f} | {byN0}")

    # FIXED Two-Trunk Win-Conditioned Reverse Search (R1 6.0/0.5 + R2 6.8/0.5)!
    r1_zs_va, r1_zs_pu, r1_zs_pr = (dict(np.load(f"data/results/revsearch_v2/rev_{sp}_r1.npz")) for sp in ("val", "pub", "priv"))
    r2_zs_va, r2_zs_pu, r2_zs_pr = (dict(np.load(f"data/results/revsearch_v2/rev_{sp}_r2.npz")) for sp in ("val", "pub", "priv"))
    r1_fp_va, r1_fp_pu, r1_fp_pr = (dict(np.load(f"data/results/revsearch_fp/rev_{sp}_r1.npz")) for sp in ("val", "pub", "priv"))
    r2_fp_va, r2_fp_pu, r2_fp_pr = (dict(np.load(f"data/results/revsearch_fp/rev_{sp}_r2.npz")) for sp in ("val", "pub", "priv"))

    sources = [
        (r1_zs_va, r1_zs_pu, r1_zs_pr, 6.0, 0.5),
        (r1_fp_va, r1_fp_pu, r1_fp_pr, 6.0, 0.5),
        (r2_zs_va, r2_zs_pu, r2_zs_pr, 6.8, 0.5),
        (r2_fp_va, r2_fp_pu, r2_fp_pr, 6.8, 0.5),
    ]
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(base_va, y, groups=q_pl))
    st_va = [build_rev_states(h_va, wr_b_fin, zt, dt) for (h_va, _, _, zt, dt) in sources]

    oof_rev = np.zeros_like(base_va)
    ws_fold = []
    for tr_i, va_i in splits:
        ll = sum(rev_likelihood_fixed(*st, y, tr_i, *st, 4000)[0] for st in st_va) / len(sources)
        bw, bn = 0.0, 1e9
        for w in np.linspace(0.0, 2.5, 51):
            _, _, nl, _ = score_lp(base_va[tr_i] + w * ll[tr_i], y[tr_i])
            if nl < bn:
                bn, bw = nl, w
        ws_fold.append(bw)
        oof_rev[va_i] = base_va[va_i] + (bw * a.rev_scale) * ll[va_i]

    w_use = float(np.mean(ws_fold)) * a.rev_scale
    sc1, ex1, nl1, _ = score_lp(oof_rev, y)
    byN1 = " ".join(f"N{n}:{score_lp(oof_rev[sz==n], y[sz==n])[0]:.4f}" for n in (5, 10, 15, 20))
    print(f"+ FIXED Rev2Trunk (w_oof={np.mean(ws_fold):.2f}, scale={a.rev_scale:.2f} -> w={w_use:.2f}): "
          f"val={sc1:.4f} ({sc1-sc0:+.4f}) ex={ex1:.4f} nll={nl1:.4f} ({nl1-nl0:+.4f}) | {byN1}")

    all_idx = np.arange(4000)
    ll_pu = np.zeros_like(base_pu)
    ll_pr = np.zeros_like(base_pr)
    for (h_va, h_pu, h_pr, zt, dt), sva in zip(sources, st_va):
        spu = build_rev_states(h_pu, wr_b_fin, zt, dt)
        spr = build_rev_states(h_pr, wr_b_fin, zt, dt)
        ll_pu += rev_likelihood_fixed(*sva, y, all_idx, *spu, 400)[0] / len(sources)
        ll_pr += rev_likelihood_fixed(*sva, y, all_idx, *spr, 400)[0] / len(sources)

    pu_raw = norm(base_pu + w_use * ll_pu)
    pr_raw = norm(base_pr + w_use * ll_pr)

    # Exact t2_28-verified EM prior (joint=True, smooth, lam=1.0)
    Tm, nll_t = fit_T(oof_rev, y)
    pi_joint = em_smooth(np.vstack([pu_raw, pr_raw]) / Tm)
    pu_adj = adjust(pu_raw, pi_joint, 1.0)
    pr_adj = adjust(pr_raw, pi_joint, 1.0)
    p_pu = (np.exp(norm(pu_adj)) @ M).argmax(1)
    p_pr = (np.exp(norm(pr_adj)) @ M).argmax(1)

    ref28 = pd.read_csv("data/submissions/t2_28_mega_ens6.csv")
    ref31 = pd.read_csv("data/submissions/t2_31_v3_2trunk_clean.csv")
    r28 = np.array([E.RANKS.index(x) for x in ref28["pred_rank"]])
    r31 = np.array([E.RANKS.index(x) for x in ref31["pred_rank"]])

    print(f"\nEM joint pi (Tm={Tm:.3f}, nll_T={nll_t:.4f}): {np.round(pi_joint, 3).tolist()}")
    print("  Pub  counts:", dict(zip(E.RANKS, np.bincount(p_pu, minlength=10).tolist())))
    print("  Priv counts:", dict(zip(E.RANKS, np.bincount(p_pr, minlength=10).tolist())))
    print(f"  Diff vs t2_31 (0.81421): Pub same={(p_pu==r31[:400]).sum()}, +-1={(np.abs(p_pu-r31[:400])==1).sum()}, >=2={(np.abs(p_pu-r31[:400])>=2).sum()}")
    print(f"  Diff vs t2_28 (0.81355): Pub same={(p_pu==r28[:400]).sum()}, +-1={(np.abs(p_pu-r28[:400])==1).sum()}, >=2={(np.abs(p_pu-r28[:400])>=2).sum()}")

    if a.write:
        sub = pd.DataFrame({"question_id": ref28["question_id"], "pred_rank": [E.RANKS[r] for r in np.concatenate([p_pu, p_pr])]})
        validate(sub)
        csv_path = OUT_DIR / f"{a.name}.csv"
        sub.to_csv(csv_path, index=False)
        np.savez(PROBS_DIR / f"{a.name}_val.npz", logp=oof_rev.astype(np.float32))
        np.savez(PROBS_DIR / f"{a.name}_public.npz", logp=pu_adj.astype(np.float32), raw_logp=pu_raw.astype(np.float32))
        np.savez(PROBS_DIR / f"{a.name}_private.npz", logp=pr_adj.astype(np.float32), raw_logp=pr_raw.astype(np.float32))
        print(f"WROTE VALIDATED SUBMISSION: {csv_path}")


if __name__ == "__main__":
    main()
