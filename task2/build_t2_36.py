"""Build & validate t2_36 (11-24 Upload #3 of 5 — STRICTLY ZERO aug5f, 100% LEAK-FREE group==0 MODELS!):
  - Root cause proved by Public LB:
      0% aug5f (t2_33) = 0.8189516 (PB)
     34% aug5f (t2_34) = 0.8173713 (-0.00158)
     71% aug5f (t2_35) = 0.8167107 (-0.00224)
  - Therefore t2_36 uses 100% CLEAN group==0 models ONLY:
      1. NEW v7_k1 (Full CosFace W + Z-Norm + HD=1 +6.5 Komi Fix + self_cls Fix, 120m!)
      2. NEW v7_fp5og1z (Trunk 2+3 CosFace W + Z-Norm + HD=1 +6.5 Komi Fix + self_cls Fix, 60-90m!)
      3. Proven t2_33 v3 kings (k1_v3 150m, fp_v3 60m, ogf_v3 119m, fp5_v3 150m, fp5ogf1_v3 180m incl. mha4=0.8141!)
      4. NEW v6 Same-Color + Top-32 HGB + 4th orthogonal t2_embed2 (240m)
      5. Legacy t2_28 anchor (540m)
  - Compares split_smooth EM vs joint_smooth EM vs Per-N calibrated EM, and prints exact Val score + NLL + diff vs t2_33!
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
    ap.add_argument("--name", default="t2_36_v7_clean_noaug")
    ap.add_argument("--em_mode", default="split_smooth", choices=["split_smooth", "split_reg", "joint_smooth"])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    meta = np.load("data/results/val_meta.npz")
    y, sz, q_pl = meta["val_truth"].astype(int), meta["val_sizes"].astype(int), meta["val_q_player"].astype(np.int64)

    cand_files = [
        # BRAND-NEW v7 (Full CosFace W + Z-Norm + HD=1 +6.5 Komi Fix + self_cls Fix, ZERO aug5f!)
        ("v7_k1_9m_pmix",   "data/task2_probs/v7_k1_9m_pairmix_d256_ens.npz"),
        ("v7_k1_9m_amix",   "data/task2_probs/v7_k1_9m_attmix_d256_ens.npz"),
        ("v7_k1_6m_pmix",   "data/task2_probs/v7_k1_6m_pairmix_d256_ens.npz"),
        ("v7_k1_6m_mha4",   "data/task2_probs/v7_k1_6m_mha4_d256_ens.npz"),
        ("v7_fp5og1_pmix",  "data/task2_probs/v7_fp5og1z_pairmix_d256_ens.npz"),
        ("v7_fp5og1_amix",  "data/task2_probs/v7_fp5og1z_attmix_d256_ens.npz"),
        ("v7_fp5og1_mha4",  "data/task2_probs/v7_fp5og1z_mha4_d256_ens.npz"),
        # v6 (Same-Color + Top-32 HGB + t2_embed2, ZERO aug5f!)
        ("v6_k1_9m_pmix",   "data/task2_probs/v6_k1_9m_pairmix_d256_ens.npz"),
        ("v6_k1_9m_amix",   "data/task2_probs/v6_k1_9m_attmix_d256_ens.npz"),
        ("v6_k1_9m_mha4",   "data/task2_probs/v6_k1_9m_mha4_d256_ens.npz"),
        ("v6_fpe2_pmix",    "data/task2_probs/v6_fp5og1e2_pairmix_d256_ens.npz"),
        ("v6_fpe2_mha4",    "data/task2_probs/v6_fp5og1e2_mha4_d256_ens.npz"),
        # Clean v3 kings (from t2_33 = 0.81895 LB + E-168/170/172, ZERO aug5f!)
        ("v3_pairmix256",   "data/task2_probs/v3_pairmix_d256_ens.npz"),
        ("v3_attmix256",    "data/task2_probs/v3_attmix_d256_ens.npz"),
        ("v3_att256",       "data/task2_probs/v3_att100_d256_ens.npz"),
        ("v3_pair128",      "data/task2_probs/v3_pair100_d128_ens.npz"),
        ("v3_att128",       "data/task2_probs/v3_att100_d128_ens.npz"),
        ("fp5ogf1_mha4",    "data/task2_probs/fp5ogf1_v3_mha4_d256_ens.npz"),
        ("fp5ogf1_pmix",    "data/task2_probs/fp5ogf1_v3_pairmix_d256_ens.npz"),
        ("fp5ogf1_amix",    "data/task2_probs/fp5ogf1_v3_attmix_d256_ens.npz"),
        ("fp5ogf1_expsc",   "data/task2_probs/fp5ogf1_v3_expscore_d256_ens.npz"),
        ("fp5_amix256",     "data/task2_probs/fp5_v3_attmix_d256_ens.npz"),
        ("fp_v3_att256",    "data/task2_probs/fp_v3_att100_d256_ens.npz"),
        ("fp_v3_pmix256",   "data/task2_probs/fp_v3_pairmix_d256_ens.npz"),
        ("ogf_v3_att256",   "data/task2_probs/ogf_v3_att100_d256_ens.npz"),
        ("ogf_v3_pmix256",  "data/task2_probs/ogf_v3_pairmix_d256_ens.npz"),
        ("ogf_expsc256",    "data/task2_probs/ogf_v3_expscore_d256_ens.npz"),
    ]
    avail = {}
    print("=== Clean group==0 Ensembles (ZERO aug5f!) ===")
    for k, p in cand_files:
        if Path(p).exists():
            avail[k] = load_ens(p)
            sc, ex, nll, _ = score_lp(avail[k][0], y)
            print(f"  {k:18s}  score={sc:.4f}  exact={ex:.4f}  nll={nll:.4f}")

    fam = {}
    def add_fam(name, wdict):
        sub = {k: v for k, v in wdict.items() if k in avail}
        if sub:
            fam[name] = tuple(blend_prob(avail, sub, i) for i in range(3))

    add_fam("v7_k1",      {"v7_k1_9m_pmix": 0.25, "v7_k1_9m_amix": 0.20, "v7_k1_6m_pmix": 0.30, "v7_k1_6m_mha4": 0.25})
    add_fam("v7_fp5og1",  {"v7_fp5og1_pmix": 0.40, "v7_fp5og1_amix": 0.35, "v7_fp5og1_mha4": 0.25})
    add_fam("v3_k1",      {"v3_pairmix256": 0.40, "v3_attmix256": 0.25, "v3_att256": 0.20, "v3_pair128": 0.10, "v3_att128": 0.05})
    add_fam("v3_fp5og1",  {"fp5ogf1_mha4": 0.35, "fp5ogf1_pmix": 0.20, "fp5ogf1_amix": 0.15, "fp5_amix256": 0.15, "fp_v3_att256": 0.15})
    add_fam("v3_ogf",     {"ogf_v3_att256": 0.40, "ogf_v3_pmix256": 0.45, "ogf_expsc256": 0.15})
    add_fam("v6_pair",    {"v6_k1_9m_pmix": 0.25, "v6_k1_9m_amix": 0.25, "v6_k1_9m_mha4": 0.20, "v6_fpe2_pmix": 0.15, "v6_fpe2_mha4": 0.15})

    print("\n=== Macro Families (100% Clean group==0) ===")
    for k, v in fam.items():
        sc, ex, nll, _ = score_lp(v[0], y)
        print(f"  {k:12s}  score={sc:.4f}  exact={ex:.4f}  nll={nll:.4f}")

    # Strict 5-fold GroupKFold OOF prob-linear optimization
    fkeys = list(fam.keys())
    P_val = np.stack([np.exp(norm(fam[k][0])) for k in fkeys], axis=0)
    gkf = GroupKFold(n_splits=5)
    oof_lp = np.zeros((4000, 10), np.float64)
    w_folds = []
    for tr, va in gkf.split(np.zeros(4000), y, q_pl):
        def obj(u):
            w = np.exp(u - u.max()); w /= w.sum()
            p = np.tensordot(w, P_val[:, tr, :], axes=([0], [0]))
            return -np.log(np.clip(p[np.arange(len(tr)), y[tr]], 1e-12, 1.0)).mean()
        res = minimize(obj, np.zeros(len(fkeys)), method="Nelder-Mead", options={"maxiter": 1500})
        w = np.exp(res.x - res.x.max()); w /= w.sum()
        w_folds.append(w)
        p_va = np.tensordot(w, P_val[:, va, :], axes=([0], [0]))
        oof_lp[va] = np.log(np.clip(p_va, 1e-12, 1.0))

    w_opt = np.mean(w_folds, axis=0)
    sc_o, ex_o, nll_o, _ = score_lp(oof_lp, y)
    print("\n=== 5-Fold GroupKFold OOF Optimal Clean Blend (ZERO aug5f!) ===")
    print("  weights:", {k: round(float(w), 3) for k, w in zip(fkeys, w_opt)})
    print(f"  OOF score={sc_o:.4f}  exact={ex_o:.4f}  nll={nll_o:.4f}")

    pw = {k: float(w) for k, w in zip(fkeys, w_opt)}
    val_lp = blend_prob(fam, pw, 0)
    pub_lp = blend_prob(fam, pw, 1)
    pri_lp = blend_prob(fam, pw, 2)
    T, nll_t = fit_T(val_lp, y)
    sc_r, ex_r, nll_r, _ = score_lp(val_lp, y)
    print(f"  Full Val: score={sc_r:.4f} exact={ex_r:.4f} nll={nll_r:.4f}  T={T:.4f} (nll_T={nll_t:.4f})")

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
