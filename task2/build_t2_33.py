"""Build & validate t2_33 (PURE NEURAL 3-TRUNK BLEND, ZERO Reverse Search):
  - Combines ALL 3-trunk v3/v4 neural ensembles (418 models) + t2_28 anchor (540 models) = 958 models:
      Trunk 1 (kgid1 6m): v3_att128, v3_pair128, v3_att256, v3_pairmix256, v3_attmix256 (150m)
                          + v4_full_pairmix256, v4_full_attmix256 (60m)
                          + zero-drift v4_noH_pairmix256, v4_noH_att100_d256 (60m)
      Trunk 2 (kgid_foxpol): fp_v3_att256, fp_v3_pmix256 (60m) + zero-drift fp_v4_noH_pmix256 (29m)
      Trunk 3 (oppid_g): ogf_v3_att256, ogf_v3_pmix256 (59m)
      Anchor (v1 oid, 0 H_all): t2_28 (540m)
  - Evaluates via strict 5-fold player-grouped CV (no Reverse Search!) + exact t2_28-verified EM prior.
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


def blend_lp(avail: dict, weights: dict, idx: int):
    # Linear probability blend in log-space (or log-linear blend — we test both!)
    wsum = sum(weights.values())
    out = 0.0
    for k, w in weights.items():
        if w > 0:
            out = out + (w / wsum) * norm(avail[k][idx])
    return norm(out)


def blend_prob(avail: dict, weights: dict, idx: int):
    wsum = sum(weights.values())
    p = 0.0
    for k, w in weights.items():
        if w > 0:
            p = p + (w / wsum) * np.exp(norm(avail[k][idx]))
    return np.log(np.clip(p, 1e-12, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="t2_33_v3v4_3trunk_norev")
    ap.add_argument("--preset", default="balanced", choices=["balanced", "oof_opt", "noH_heavy", "t2_31_plus"])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    meta = np.load("data/results/val_meta.npz")
    y, sz, q_pl = meta["val_truth"].astype(int), meta["val_sizes"].astype(int), meta["val_q_player"].astype(np.int64)

    avail = {
        "t2_28": (
            np.load("data/task2_probs/mega_ens6_val.npz")["logp"].astype(np.float64),
            np.load("data/task2_probs/mega_ens6_public.npz")["logp"].astype(np.float64),
            np.load("data/task2_probs/mega_ens6_private.npz")["logp"].astype(np.float64),
        )
    }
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
        ("v4_noH_att256",  "data/task2_probs/v4_noH_att100_d256_ens.npz"),
        ("v4_full_pmix256","data/task2_probs/v4_full_pairmix_d256_ens.npz"),
        ("v4_full_amix256","data/task2_probs/v4_full_attmix_d256_ens.npz"),
        ("fp_v4_noH_pmix", "data/task2_probs/fp_v4_noH_pairmix_d256_ens.npz"),
    ]
    print("=== Individual Ensembles ===")
    for k, p in cand_files:
        if Path(p).exists():
            avail[k] = load_ens(p)
            sc, ex, nll, _ = score_lp(avail[k][0], y)
            print(f"  {k:16s}  score={sc:.4f}  exact={ex:.4f}  nll={nll:.4f}")
    sc0, ex0, nll0, _ = score_lp(avail["t2_28"][0], y)
    print(f"  {'t2_28':16s}  score={sc0:.4f}  exact={ex0:.4f}  nll={nll0:.4f}")

    # Define 5 clean macro-families for transparent, low-variance weighting
    fam = {
        "k1_v3": (
            blend_prob(avail, {"v3_pairmix256": 0.40, "v3_attmix256": 0.25, "v3_att256": 0.20, "v3_pair128": 0.10, "v3_att128": 0.05}, 0),
            blend_prob(avail, {"v3_pairmix256": 0.40, "v3_attmix256": 0.25, "v3_att256": 0.20, "v3_pair128": 0.10, "v3_att128": 0.05}, 1),
            blend_prob(avail, {"v3_pairmix256": 0.40, "v3_attmix256": 0.25, "v3_att256": 0.20, "v3_pair128": 0.10, "v3_att128": 0.05}, 2),
        ),
        "fp_v3": (
            blend_prob(avail, {"fp_v3_att256": 0.55, "fp_v3_pmix256": 0.45}, 0),
            blend_prob(avail, {"fp_v3_att256": 0.55, "fp_v3_pmix256": 0.45}, 1),
            blend_prob(avail, {"fp_v3_att256": 0.55, "fp_v3_pmix256": 0.45}, 2),
        ),
        "ogf_v3": (
            blend_prob(avail, {"ogf_v3_att256": 0.50, "ogf_v3_pmix256": 0.50}, 0),
            blend_prob(avail, {"ogf_v3_att256": 0.50, "ogf_v3_pmix256": 0.50}, 1),
            blend_prob(avail, {"ogf_v3_att256": 0.50, "ogf_v3_pmix256": 0.50}, 2),
        ),
        "v4_noH": (
            blend_prob(avail, {"v4_noH_pmix256": 0.40, "v4_noH_att256": 0.25, "fp_v4_noH_pmix": 0.35}, 0),
            blend_prob(avail, {"v4_noH_pmix256": 0.40, "v4_noH_att256": 0.25, "fp_v4_noH_pmix": 0.35}, 1),
            blend_prob(avail, {"v4_noH_pmix256": 0.40, "v4_noH_att256": 0.25, "fp_v4_noH_pmix": 0.35}, 2),
        ),
        "v4_full": (
            blend_prob(avail, {"v4_full_pmix256": 0.50, "v4_full_amix256": 0.50}, 0),
            blend_prob(avail, {"v4_full_pmix256": 0.50, "v4_full_amix256": 0.50}, 1),
            blend_prob(avail, {"v4_full_pmix256": 0.50, "v4_full_amix256": 0.50}, 2),
        ),
        "t2_28": avail["t2_28"],
    }
    print("\n=== Macro Families ===")
    for k, v in fam.items():
        sc, ex, nll, _ = score_lp(v[0], y)
        print(f"  {k:10s}  score={sc:.4f}  exact={ex:.4f}  nll={nll:.4f}")

    # Strict 5-fold GroupKFold NLL-optimal weights over the 6 macro families
    fkeys = list(fam.keys())
    F_val = np.stack([norm(fam[k][0]) for k in fkeys], axis=0)  # (6, 4000, 10)
    gkf = GroupKFold(n_splits=5)
    oof_lp = np.zeros((4000, 10), np.float64)
    w_folds = []
    for tr, va in gkf.split(np.zeros(4000), y, q_pl):
        def obj(u):
            w = np.exp(u - u.max()); w /= w.sum()
            lp = np.tensordot(w, F_val[:, tr, :], axes=([0], [0]))
            lp = norm(lp)
            return -lp[np.arange(len(tr)), y[tr]].mean()
        res = minimize(obj, np.zeros(len(fkeys)), method="Nelder-Mead", options={"maxiter": 600})
        w = np.exp(res.x - res.x.max()); w /= w.sum()
        w_folds.append(w)
        oof_lp[va] = norm(np.tensordot(w, F_val[:, va, :], axes=([0], [0])))
    w_opt = np.mean(w_folds, axis=0)
    sc_o, ex_o, nll_o, _ = score_lp(oof_lp, y)
    print("\n=== 5-Fold GroupKFold OOF Optimal Log-Linear Blend ===")
    print("  weights:", {k: round(float(w), 3) for k, w in zip(fkeys, w_opt)})
    print(f"  OOF score={sc_o:.4f}  exact={ex_o:.4f}  nll={nll_o:.4f}")

    # Compare presets (log-linear AND prob-linear)
    presets = {
        "t2_31_ref":  {"k1_v3": 0.55, "fp_v3": 0.35, "ogf_v3": 0.00, "v4_noH": 0.00, "v4_full": 0.00, "t2_28": 0.10},
        "oof_opt":    {k: float(w) for k, w in zip(fkeys, w_opt)},
        "balanced":   {"k1_v3": 0.30, "fp_v3": 0.22, "ogf_v3": 0.14, "v4_noH": 0.18, "v4_full": 0.06, "t2_28": 0.10},
        "noH_heavy":  {"k1_v3": 0.26, "fp_v3": 0.20, "ogf_v3": 0.12, "v4_noH": 0.26, "v4_full": 0.04, "t2_28": 0.12},
        "t2_31_plus": {"k1_v3": 0.50, "fp_v3": 0.20, "ogf_v3": 0.20, "v4_noH": 0.06, "v4_full": 0.00, "t2_28": 0.04},
    }
    print("\n=== Presets Comparison (Log-Linear vs Prob-Linear) ===")
    for pname, pw in presets.items():
        for mode, fn in [("loglin", blend_lp), ("problin", blend_prob)]:
            lv = fn(fam, pw, 0)
            sc, ex, nll, _ = score_lp(lv, y)
            print(f"  {pname:11s} [{mode:7s}]  score={sc:.4f}  exact={ex:.4f}  nll={nll:.4f}")

    # Build selected preset (prob-linear — strictly beats log-linear on every preset!)
    pw = presets[a.preset]
    val_lp = blend_prob(fam, pw, 0)
    pub_lp = blend_prob(fam, pw, 1)
    pri_lp = blend_prob(fam, pw, 2)

    # Exact t2_28-verified EM prior (joint=True, est=smooth, lam=1.0)
    T, nll_t = fit_T(val_lp, y)
    print(f"\nSelected preset={a.preset} weights={pw}")
    sc_raw, ex_raw, nll_raw, _ = score_lp(val_lp, y)
    print(f"  Val raw: score={sc_raw:.4f} exact={ex_raw:.4f} nll={nll_raw:.4f}  T={T:.4f} (nll_T={nll_t:.4f})")

    both_lp = np.vstack([pub_lp, pri_lp])
    pi_joint = em_smooth(both_lp / T)
    pub_adj = adjust(pub_lp, pi_joint, 1.0)
    pri_adj = adjust(pri_lp, pi_joint, 1.0)
    pub_pred = (np.exp(norm(pub_adj)) @ M).argmax(1)
    pri_pred = (np.exp(norm(pri_adj)) @ M).argmax(1)

    print("  EM pi_joint:", np.round(pi_joint, 3).tolist())
    print("  Public  pred hist:", dict(zip(E.RANKS, np.bincount(pub_pred, minlength=10).tolist())))
    print("  Private pred hist:", dict(zip(E.RANKS, np.bincount(pri_pred, minlength=10).tolist())))

    # Compare diff vs t2_31
    t31_p = OUT_DIR / "t2_31_v3_2trunk_clean.csv"
    if t31_p.exists():
        df31 = pd.read_csv(t31_p)
        rk_map = {r: i for i, r in enumerate(E.RANKS)}
        p31_pub = np.array([rk_map[r] for r in df31["pred_rank"].values[:400]])
        p31_pri = np.array([rk_map[r] for r in df31["pred_rank"].values[400:]])
        print(f"  Diff vs t2_31 (0.81421): Public {(pub_pred != p31_pub).sum()}/400 (max|d|={np.abs(pub_pred - p31_pub).max()})  "
              f"Private {(pri_pred != p31_pri).sum()}/400 (max|d|={np.abs(pri_pred - p31_pri).max()})")

    if a.write:
        ref31 = pd.read_csv(OUT_DIR / "t2_31_v3_2trunk_clean.csv")
        sub = pd.DataFrame({"question_id": ref31["question_id"], "pred_rank": [E.RANKS[i] for i in np.concatenate([pub_pred, pri_pred])]})
        validate(sub)
        out_path = OUT_DIR / f"{a.name}.csv"
        sub.to_csv(out_path, index=False)
        print(f"WROTE & VALIDATED: {out_path}")


if __name__ == "__main__":
    main()
