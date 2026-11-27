"""Build & validate t2_34 (11-24 Upload #1):
  Combines ALL 3-trunk v3 + v5 neural ensembles (788+ new models + t2_28 anchor):
    - Trunk 1 Super-9m v5 (newpol set_pfkfoxa/pfkflBa/pfkfxma + set_embT + 5-fold --aug_oid ALL 7,903 players!):
        k1_9m_v5_newpol_pairmix_d256, k1_9m_v5_newpol_attmix_d256,
        k1_9m_v5_aug5f_pairmix_d256 (5-fold OOF!), k1_9m_v5_classic_pairmix_d256
    - Trunk 1 6m v3: v3_pairmix256, v3_attmix256, v3_att256, v3_pair128, v3_att128
    - Trunk 2 Super-5m m=0.30 (E-168 + E-170):
        fp5_v3_pairmix_d256, fp5_v3_attmix_d256, fp5_v3_att100_d256,
        fp5_v3_sord_d384, fp5_v3_expscore_d256 (+ legacy fp_v3_att256, fp_v3_pmix256)
    - Trunk 3 oppid_g (E-162 + E-170):
        ogf_v3_att256, ogf_v3_pmix256, ogf_v3_sord_d384, ogf_v3_expscore_d256
  Strict 5-fold GroupKFold OOF weight optimization (prob-linear) + exact EM prior.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from task2 import evalkit as E
from task2.baseline import OUT_DIR, validate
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


def blend_prob(d: dict, w: dict, idx: int):
    ws = sum(v for k, v in w.items() if v > 0 and k in d)
    p = sum((v / ws) * np.exp(norm(d[k][idx])) for k, v in w.items() if v > 0 and k in d)
    return np.log(np.clip(p, 1e-12, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="t2_34_v5_super3trunk")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    meta = np.load("data/results/val_meta.npz")
    y, sz, q_pl = meta["val_truth"].astype(int), meta["val_sizes"].astype(int), meta["val_q_player"].astype(np.int64)

    cand_files = [
        # NEW E-169 (9-model super kgid1 + newpol + set_embT + 5-fold aug_oid!)
        ("k1_9m_newpol_pmix", "data/task2_probs/k1_9m_v5_newpol_pairmix_d256_ens.npz"),
        ("k1_9m_newpol_amix", "data/task2_probs/k1_9m_v5_newpol_attmix_d256_ens.npz"),
        ("k1_9m_aug5f_pmix",  "data/task2_probs/k1_9m_v5_aug5f_pairmix_d256_ens.npz"),
        ("k1_9m_classic_pmix","data/task2_probs/k1_9m_v5_classic_pairmix_d256_ens.npz"),
        # NEW E-168 + E-170 (5-model m=0.30 kgid_foxpol + SORD d384 + expscore!)
        ("fp5_pmix256",       "data/task2_probs/fp5_v3_pairmix_d256_ens.npz"),
        ("fp5_amix256",       "data/task2_probs/fp5_v3_attmix_d256_ens.npz"),
        ("fp5_att100",        "data/task2_probs/fp5_v3_att100_d256_ens.npz"),
        ("fp5_sord384",       "data/task2_probs/fp5_v3_sord_d384_ens.npz"),
        ("fp5_expsc256",      "data/task2_probs/fp5_v3_expscore_d256_ens.npz"),
        # NEW E-170 oppid_g SORD d384 + expscore
        ("ogf_sord384",       "data/task2_probs/ogf_v3_sord_d384_ens.npz"),
        ("ogf_expsc256",      "data/task2_probs/ogf_v3_expscore_d256_ens.npz"),
        # Previous v3 (from t2_33 = 0.81895 LB)
        ("v3_pairmix256",     "data/task2_probs/v3_pairmix_d256_ens.npz"),
        ("v3_attmix256",      "data/task2_probs/v3_attmix_d256_ens.npz"),
        ("v3_att256",         "data/task2_probs/v3_att100_d256_ens.npz"),
        ("v3_pair128",        "data/task2_probs/v3_pair100_d128_ens.npz"),
        ("v3_att128",         "data/task2_probs/v3_att100_d128_ens.npz"),
        ("fp_v3_att256",      "data/task2_probs/fp_v3_att100_d256_ens.npz"),
        ("fp_v3_pmix256",     "data/task2_probs/fp_v3_pairmix_d256_ens.npz"),
        ("ogf_v3_att256",     "data/task2_probs/ogf_v3_att100_d256_ens.npz"),
        ("ogf_v3_pmix256",    "data/task2_probs/ogf_v3_pairmix_d256_ens.npz"),
    ]
    avail = {}
    print("=== Individual Ensembles (Val 4000) ===")
    for k, p in cand_files:
        if Path(p).exists():
            avail[k] = load_ens(p)
            sc, ex, nll, _ = score_lp(avail[k][0], y)
            print(f"  {k:20s}  score={sc:.4f}  exact={ex:.4f}  nll={nll:.4f}")

    # Macro families
    fam = {
        "k1_9m_newpol": tuple(blend_prob(avail, {"k1_9m_newpol_pmix": 0.55, "k1_9m_newpol_amix": 0.45}, i) for i in range(3)),
        "k1_9m_aug5f":  avail["k1_9m_aug5f_pmix"],
        "k1_9m_classic":avail["k1_9m_classic_pmix"],
        "k1_6m_v3":     tuple(blend_prob(avail, {"v3_pairmix256": 0.40, "v3_attmix256": 0.25, "v3_att256": 0.20, "v3_pair128": 0.10, "v3_att128": 0.05}, i) for i in range(3)),
        "fp5_v3":       tuple(blend_prob(avail, {"fp5_pmix256": 0.30, "fp5_amix256": 0.25, "fp5_att100": 0.15, "fp5_sord384": 0.15, "fp5_expsc256": 0.15}, i) for i in range(3)),
        "ogf_v3_plus":  tuple(blend_prob(avail, {"ogf_v3_att256": 0.25, "ogf_v3_pmix256": 0.30, "ogf_sord384": 0.25, "ogf_expsc256": 0.20}, i) for i in range(3)),
    }
    print("\n=== Macro Families ===")
    for k, v in fam.items():
        sc, ex, nll, _ = score_lp(v[0], y)
        print(f"  {k:16s}  score={sc:.4f}  exact={ex:.4f}  nll={nll:.4f}")

    # Strict 5-fold GroupKFold OOF prob-linear optimization
    fkeys = list(fam.keys())
    P_val = np.stack([np.exp(norm(fam[k][0])) for k in fkeys], axis=0)  # (F, 4000, 10)
    gkf = GroupKFold(n_splits=5)
    oof_lp = np.zeros((4000, 10), np.float64)
    w_folds = []
    for tr, va in gkf.split(np.zeros(4000), y, q_pl):
        def obj(u):
            w = np.exp(u - u.max()); w /= w.sum()
            p = np.tensordot(w, P_val[:, tr, :], axes=([0], [0]))
            return -np.log(np.clip(p[np.arange(len(tr)), y[tr]], 1e-12, 1.0)).mean()
        res = minimize(obj, np.zeros(len(fkeys)), method="Nelder-Mead", options={"maxiter": 1000})
        w = np.exp(res.x - res.x.max()); w /= w.sum()
        w_folds.append(w)
        p_va = np.tensordot(w, P_val[:, va, :], axes=([0], [0]))
        oof_lp[va] = np.log(np.clip(p_va, 1e-12, 1.0))

    w_opt = np.mean(w_folds, axis=0)
    sc_o, ex_o, nll_o, _ = score_lp(oof_lp, y)
    print("\n=== 5-Fold GroupKFold OOF Optimal Prob-Linear Blend ===")
    print("  weights:", {k: round(float(w), 3) for k, w in zip(fkeys, w_opt)})
    print(f"  OOF score={sc_o:.4f}  exact={ex_o:.4f}  nll={nll_o:.4f}")

    # Use OOF optimal weights
    pw = {k: float(w) for k, w in zip(fkeys, w_opt)}
    val_lp = blend_prob(fam, pw, 0)
    pub_lp = blend_prob(fam, pw, 1)
    pri_lp = blend_prob(fam, pw, 2)
    T, nll_t = fit_T(val_lp, y)
    sc_r, ex_r, nll_r, _ = score_lp(val_lp, y)
    print(f"  Full Val: score={sc_r:.4f} exact={ex_r:.4f} nll={nll_r:.4f}  T={T:.4f} (nll_T={nll_t:.4f})")

    both_lp = np.vstack([pub_lp, pri_lp])
    pi_joint = em_smooth(both_lp / T)
    pub_adj = adjust(pub_lp, pi_joint, 1.0)
    pri_adj = adjust(pri_lp, pi_joint, 1.0)
    pub_pred = (np.exp(norm(pub_adj)) @ M).argmax(1)
    pri_pred = (np.exp(norm(pri_adj)) @ M).argmax(1)

    print("  EM pi_joint:", np.round(pi_joint, 3).tolist())
    print("  Public  pred hist:", dict(zip(E.RANKS, np.bincount(pub_pred, minlength=10).tolist())))
    print("  Private pred hist:", dict(zip(E.RANKS, np.bincount(pri_pred, minlength=10).tolist())))

    ref33 = pd.read_csv(OUT_DIR / "t2_33_v3v4_3trunk_norev.csv")
    rk_map = {r: i for i, r in enumerate(E.RANKS)}
    p33_pub = np.array([rk_map[r] for r in ref33["pred_rank"].values[:400]])
    p33_pri = np.array([rk_map[r] for r in ref33["pred_rank"].values[400:]])
    print(f"  Diff vs t2_33 (0.81895): Public {(pub_pred != p33_pub).sum()}/400 (max|d|={np.abs(pub_pred - p33_pub).max()})  "
          f"Private {(pri_pred != p33_pri).sum()}/400 (max|d|={np.abs(pri_pred - p33_pri).max()})")

    if a.write:
        sub = pd.DataFrame({"question_id": ref33["question_id"], "pred_rank": [E.RANKS[i] for i in np.concatenate([pub_pred, pri_pred])]})
        validate(sub)
        out_path = OUT_DIR / f"{a.name}.csv"
        sub.to_csv(out_path, index=False)
        print(f"WROTE & VALIDATED: {out_path}")


if __name__ == "__main__":
    main()
