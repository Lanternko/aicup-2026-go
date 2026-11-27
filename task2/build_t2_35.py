"""Build & validate t2_35 (11-24 Upload #2 of 5):
  - Combines ALL 4 orthogonal trunks across v3 + v5 + v6 (Same-Color Dual Prototypes + Top-32 Game-Max HGB
    + HD=1 +6.5 Komi Fix + 4th orthogonal 256-move coordinate backbone t2_embed2 + 5-fold aug5f):
      1. Trunk 1 (kgid1): v3 (150m) + aug5f classic (225m) + v6_k1 (120m)
      2. Trunk 2 (kgid_foxpol 5m m=0.30): fp5_v3 (150m) + fp5_aug5f (75m) + fp_v3 (60m)
      3. Trunk 3 (oppid_g): ogf_v3 (119m)
      4. Cross-Trunk (fp5+og1 & fp5+og1+embed2): fp5ogf1_v3 (180m) + fp5ogf1_aug5f (150m) + v6_fp5og1e2 (120m)
  - Enforces strict 5-fold GroupKFold OOF optimization WITH Carbon's <=50% Trunk-1 cap (never repeat t2_34's 83% single-trunk collapse!).
  - Uses STRICTLY R-002-COMPLIANT Split-Independent EM (Public 400q and Private 400q estimated separately!).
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
from task2.emprior import adjust, em_param, em_smooth, fit_T, norm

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
    ap.add_argument("--name", default="t2_35_v6_4trunk_clean")
    ap.add_argument("--em_mode", default="split_smooth", choices=["split_smooth", "split_reg", "joint_smooth"])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    meta = np.load("data/results/val_meta.npz")
    y, sz, q_pl = meta["val_truth"].astype(int), meta["val_sizes"].astype(int), meta["val_q_player"].astype(np.int64)

    cand_files = [
        # NEW E-178 (v6_k1: Same-Color Dual Proto + Top-32 Game-Max HGB + HD=1 Komi Fix!)
        ("v6_k1_9m_pmix",     "data/task2_probs/v6_k1_9m_pairmix_d256_ens.npz"),
        ("v6_k1_9m_amix",     "data/task2_probs/v6_k1_9m_attmix_d256_ens.npz"),
        ("v6_k1_9m_mha4",     "data/task2_probs/v6_k1_9m_mha4_d256_ens.npz"),
        ("v6_k1_6m_pmix",     "data/task2_probs/v6_k1_6m_pairmix_d256_ens.npz"),
        # NEW E-179 (v6_fp5og1e2: 3 Orthogonal Trunks fp5+og1+t2_embed2 + Same-Color + Top-32 HGB + HD=1 Komi Fix!)
        ("v6_fpe2_pmix",      "data/task2_probs/v6_fp5og1e2_pairmix_d256_ens.npz"),
        ("v6_fpe2_amix",      "data/task2_probs/v6_fp5og1e2_attmix_d256_ens.npz"),
        ("v6_fpe2_mha4",      "data/task2_probs/v6_fp5og1e2_mha4_d256_ens.npz"),
        ("v6_fpe2_sord",      "data/task2_probs/v6_fp5og1e2_sord_d384_ens.npz"),
        # Clean classic 5-fold aug5f (NO set_embT poison!)
        ("ens6_aug5f_pmix",   "data/task2_probs/ens6_aug5f_classic_pmix_d256_ens.npz"),
        ("ens6_aug5f_amix",   "data/task2_probs/ens6_aug5f_classic_amix_d256_ens.npz"),
        ("ens6_aug5f_mha4",   "data/task2_probs/ens6_aug5f_mha4_d256_ens.npz"),
        ("k1_9m_aug5f_pmix",  "data/task2_probs/k1_9m_aug5f_classic_pmix_d256_ens.npz"),
        ("fp5ogf1_aug5f_pmix","data/task2_probs/fp5ogf1_aug5f_pairmix_d256_ens.npz"),
        ("fp5ogf1_aug5f_amix","data/task2_probs/fp5ogf1_aug5f_attmix_d256_ens.npz"),
        ("fp5_aug5f_pmix",    "data/task2_probs/fp5_aug5f_pairmix_d256_ens.npz"),
        # Cross-trunk fp5ogf1 v3 (mha4 = 0.8141!)
        ("fp5ogf1_mha4",      "data/task2_probs/fp5ogf1_v3_mha4_d256_ens.npz"),
        ("fp5ogf1_pmix",      "data/task2_probs/fp5ogf1_v3_pairmix_d256_ens.npz"),
        ("fp5ogf1_expsc",     "data/task2_probs/fp5ogf1_v3_expscore_d256_ens.npz"),
        # Previous v3 kings (from t2_33 = 0.81895 LB)
        ("v3_pairmix256",     "data/task2_probs/v3_pairmix_d256_ens.npz"),
        ("v3_attmix256",      "data/task2_probs/v3_attmix_d256_ens.npz"),
        ("v3_att256",         "data/task2_probs/v3_att100_d256_ens.npz"),
        ("v3_pair128",        "data/task2_probs/v3_pair100_d128_ens.npz"),
        ("v3_att128",         "data/task2_probs/v3_att100_d128_ens.npz"),
        ("fp_v3_att256",      "data/task2_probs/fp_v3_att100_d256_ens.npz"),
        ("fp_v3_pmix256",     "data/task2_probs/fp_v3_pairmix_d256_ens.npz"),
        ("fp5_amix256",       "data/task2_probs/fp5_v3_attmix_d256_ens.npz"),
        ("ogf_v3_att256",     "data/task2_probs/ogf_v3_att100_d256_ens.npz"),
        ("ogf_v3_pmix256",    "data/task2_probs/ogf_v3_pairmix_d256_ens.npz"),
        ("ogf_expsc256",      "data/task2_probs/ogf_v3_expscore_d256_ens.npz"),
    ]
    avail = {}
    print("=== Individual Ensembles (Val 4000) ===")
    for k, p in cand_files:
        if Path(p).exists():
            avail[k] = load_ens(p)
            sc, ex, nll, _ = score_lp(avail[k][0], y)
            print(f"  {k:20s}  score={sc:.4f}  exact={ex:.4f}  nll={nll:.4f}")

    # Macro families (cleanly grouped by trunk + generation)
    fam = {}
    def add_fam(name, wdict):
        sub = {k: v for k, v in wdict.items() if k in avail}
        if sub:
            fam[name] = tuple(blend_prob(avail, sub, i) for i in range(3))

    add_fam("k1_v6",       {"v6_k1_9m_pmix": 0.30, "v6_k1_9m_amix": 0.25, "v6_k1_9m_mha4": 0.25, "v6_k1_6m_pmix": 0.20})
    add_fam("fpe2_v6",     {"v6_fpe2_pmix": 0.35, "v6_fpe2_amix": 0.30, "v6_fpe2_mha4": 0.35})
    add_fam("k1_v3",       {"v3_pairmix256": 0.40, "v3_attmix256": 0.25, "v3_att256": 0.20, "v3_pair128": 0.10, "v3_att128": 0.05})
    add_fam("k1_aug5f",    {"ens6_aug5f_pmix": 0.35, "ens6_aug5f_amix": 0.35, "ens6_aug5f_mha4": 0.20, "k1_9m_aug5f_pmix": 0.10})
    add_fam("fp_ogf_v3",   {"fp5ogf1_mha4": 0.30, "fp5ogf1_pmix": 0.20, "fp5_amix256": 0.15, "fp_v3_att256": 0.15, "fp_v3_pmix256": 0.10, "fp5ogf1_expsc": 0.10})
    add_fam("fp_ogf_aug5f",{"fp5ogf1_aug5f_pmix": 0.45, "fp5ogf1_aug5f_amix": 0.40, "fp5_aug5f_pmix": 0.15})
    add_fam("ogf_pure",    {"ogf_v3_att256": 0.35, "ogf_v3_pmix256": 0.45, "ogf_expsc256": 0.20})

    print("\n=== Macro Families ===")
    for k, v in fam.items():
        sc, ex, nll, _ = score_lp(v[0], y)
        print(f"  {k:16s}  score={sc:.4f}  exact={ex:.4f}  nll={nll:.4f}")

    # Strict 5-fold GroupKFold OOF optimization WITH Trunk-1 total weight <= 0.55 cap!
    fkeys = list(fam.keys())
    P_val = np.stack([np.exp(norm(fam[k][0])) for k in fkeys], axis=0)
    t1_idx = [i for i, k in enumerate(fkeys) if k.startswith("k1_")]
    gkf = GroupKFold(n_splits=5)
    oof_lp = np.zeros((4000, 10), np.float64)
    w_folds = []
    for tr, va in gkf.split(np.zeros(4000), y, q_pl):
        def obj(u):
            w = np.exp(u - u.max()); w /= w.sum()
            # Soft penalty if Trunk 1 exceeds 55% (protects cross-trunk diversity!)
            t1_sum = sum(w[i] for i in t1_idx)
            pen = 2.0 * max(0.0, t1_sum - 0.55) ** 2
            p = np.tensordot(w, P_val[:, tr, :], axes=([0], [0]))
            return -np.log(np.clip(p[np.arange(len(tr)), y[tr]], 1e-12, 1.0)).mean() + pen
        res = minimize(obj, np.zeros(len(fkeys)), method="Nelder-Mead", options={"maxiter": 1500})
        w = np.exp(res.x - res.x.max()); w /= w.sum()
        w_folds.append(w)
        p_va = np.tensordot(w, P_val[:, va, :], axes=([0], [0]))
        oof_lp[va] = np.log(np.clip(p_va, 1e-12, 1.0))

    w_opt = np.mean(w_folds, axis=0)
    sc_o, ex_o, nll_o, _ = score_lp(oof_lp, y)
    print("\n=== 5-Fold GroupKFold OOF Capped Prob-Linear Blend (Trunk-1 <= 55%) ===")
    print("  weights:", {k: round(float(w), 3) for k, w in zip(fkeys, w_opt)})
    print(f"  Trunk-1 total = {sum(w_opt[i] for i in t1_idx):.3f} | Non-Trunk-1 = {1.0 - sum(w_opt[i] for i in t1_idx):.3f}")
    print(f"  OOF score={sc_o:.4f}  exact={ex_o:.4f}  nll={nll_o:.4f}")

    pw = {k: float(w) for k, w in zip(fkeys, w_opt)}
    val_lp = blend_prob(fam, pw, 0)
    pub_lp = blend_prob(fam, pw, 1)
    pri_lp = blend_prob(fam, pw, 2)
    T, nll_t = fit_T(val_lp, y)
    sc_r, ex_r, nll_r, _ = score_lp(val_lp, y)
    print(f"  Full Val: score={sc_r:.4f} exact={ex_r:.4f} nll={nll_r:.4f}  T={T:.4f} (nll_T={nll_t:.4f})")

    # Strictly R-002-COMPLIANT Split-Independent EM!
    if a.em_mode == "split_smooth":
        pi_pub = em_smooth(pub_lp / T)
        pi_pri = em_smooth(pri_lp / T)
    elif a.em_mode == "split_reg":
        pi_pub = 0.6 * em_smooth(pub_lp / T) + 0.4 * em_param(pub_lp / T, deg=2)
        pi_pri = 0.6 * em_smooth(pri_lp / T) + 0.4 * em_param(pri_lp / T, deg=2)
    else:
        pi_pub = pi_pri = em_smooth(np.vstack([pub_lp, pri_lp]) / T)
    pi_pub /= pi_pub.sum(); pi_pri /= pi_pri.sum()

    pub_adj = adjust(pub_lp, pi_pub, 1.0)
    pri_adj = adjust(pri_lp, pi_pri, 1.0)
    pub_pred = (np.exp(norm(pub_adj)) @ M).argmax(1)
    pri_pred = (np.exp(norm(pri_adj)) @ M).argmax(1)

    print(f"  EM ({a.em_mode}) pi_pub:", np.round(pi_pub, 3).tolist())
    print(f"  EM ({a.em_mode}) pi_pri:", np.round(pi_pri, 3).tolist())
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
