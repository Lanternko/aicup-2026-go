"""Carbon Top 1 Gate Test: Strictly R-002-Clean Independent Per-N Temperature-Calibrated EM.
Tests Per-N temperature calibration (T_5, T_10, T_15, T_20) + split-independent regularized EM
(0.6 * em_smooth + 0.4 * em_param) on Val 5-fold GroupKFold + 200x skewed-prior 400-question sims!
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.model_selection import GroupKFold

from task2.build_t2_33 import M, load_ens, blend_prob, score_lp
from task2.emprior import adjust, em_param, em_smooth, fit_T, norm

SIZES = (5, 10, 15, 20)


def fit_TN(val_lp: np.ndarray, y: np.ndarray, sz: np.ndarray) -> dict[int, float]:
    out = {}
    for n in SIZES:
        m = (sz == n)
        T, _ = fit_T(val_lp[m], y[m])
        out[n] = float(T)
    return out


def scale_by_TN(lp: np.ndarray, sz: np.ndarray, TN: dict[int, float]) -> np.ndarray:
    out = np.empty_like(lp, dtype=np.float64)
    for n in SIZES:
        m = (sz == n)
        if m.any():
            out[m] = norm(lp[m] / TN[n])
    return out


def est_pi_reg(lp_cal: np.ndarray) -> np.ndarray:
    p1 = em_smooth(lp_cal)
    p2 = em_param(lp_cal, deg=2)
    pi = 0.6 * p1 + 0.4 * p2
    return pi / pi.sum()


def main():
    meta = np.load("data/results/val_meta.npz")
    y, sz, q_pl = meta["val_truth"].astype(int), meta["val_sizes"].astype(int), meta["val_q_player"].astype(np.int64)

    # Reconstruct t2_33 (0.81895 LB) exact probabilities
    avail = {
        "t2_28": (
            np.load("data/task2_probs/mega_ens6_val.npz")["logp"].astype(np.float64),
            np.load("data/task2_probs/mega_ens6_public.npz")["logp"].astype(np.float64),
            np.load("data/task2_probs/mega_ens6_private.npz")["logp"].astype(np.float64),
        ),
        "v3_att128":      load_ens("data/task2_probs/v3_att100_d128_ens.npz"),
        "v3_pair128":     load_ens("data/task2_probs/v3_pair100_d128_ens.npz"),
        "v3_att256":      load_ens("data/task2_probs/v3_att100_d256_ens.npz"),
        "v3_pairmix256":  load_ens("data/task2_probs/v3_pairmix_d256_ens.npz"),
        "v3_attmix256":   load_ens("data/task2_probs/v3_attmix_d256_ens.npz"),
        "fp_v3_att256":   load_ens("data/task2_probs/fp_v3_att100_d256_ens.npz"),
        "fp_v3_pmix256":  load_ens("data/task2_probs/fp_v3_pairmix_d256_ens.npz"),
        "ogf_v3_att256":  load_ens("data/task2_probs/ogf_v3_att100_d256_ens.npz"),
        "ogf_v3_pmix256": load_ens("data/task2_probs/ogf_v3_pairmix_d256_ens.npz"),
    }
    fam = {
        "k1_v3":  tuple(blend_prob(avail, {"v3_pairmix256": 0.40, "v3_attmix256": 0.25, "v3_att256": 0.20, "v3_pair128": 0.10, "v3_att128": 0.05}, i) for i in range(3)),
        "fp_v3":  tuple(blend_prob(avail, {"fp_v3_att256": 0.55, "fp_v3_pmix256": 0.45}, i) for i in range(3)),
        "ogf_v3": tuple(blend_prob(avail, {"ogf_v3_att256": 0.50, "ogf_v3_pmix256": 0.50}, i) for i in range(3)),
        "t2_28":  avail["t2_28"],
    }
    w33 = {"k1_v3": 0.618, "fp_v3": 0.114, "ogf_v3": 0.260, "t2_28": 0.008}
    val_lp = blend_prob(fam, w33, 0)
    pub_lp = blend_prob(fam, w33, 1)
    pri_lp = blend_prob(fam, w33, 2)

    TN = fit_TN(val_lp, y, sz)
    T_all, _ = fit_T(val_lp, y)
    print(f"T_all={T_all:.3f} | T_N={ {k: round(v, 3) for k, v in TN.items()} }")

    # 5-fold GroupKFold OOF check of Per-N calibration on Val (uniform prior)
    gkf = GroupKFold(n_splits=5)
    oof_cal = np.zeros_like(val_lp)
    for tr, va in gkf.split(val_lp, y, q_pl):
        tn = fit_TN(val_lp[tr], y[tr], sz[tr])
        oof_cal[va] = scale_by_TN(val_lp[va], sz[va], tn)
    sc0, ex0, nl0, _ = score_lp(val_lp, y)
    sc1, ex1, nl1, _ = score_lp(oof_cal, y)
    print(f"Val uniform: raw={sc0:.4f} (nll={nl0:.4f}) -> Per-N OOF={sc1:.4f} ({sc1-sc0:+.4f}, nll={nl1:.4f}, {nl1-nl0:+.4f})")

    # 200x skewed-prior 400-question simulation (mimicking Public D=0.131 skewed prior!)
    rng = np.random.default_rng(2026)
    by_r = [np.flatnonzero(y == r) for r in range(10)]
    pi_true_base = np.array([0.13, 0.12, 0.12, 0.11, 0.08, 0.09, 0.09, 0.09, 0.09, 0.08])
    diffs = []
    for _ in range(200):
        # random Dirichlet jitter around realistic skewed prior
        pi_s = rng.dirichlet(pi_true_base * 60.0)
        cnts = rng.multinomial(400, pi_s)
        idx = np.concatenate([rng.choice(by_r[r], cnts[r], replace=True) for r in range(10)])
        lp_s, y_s, sz_s = val_lp[idx], y[idx], sz[idx]
        # Old method: single T_all + em_smooth on raw lp
        pi_old = em_smooth(lp_s / T_all)
        sc_old = score_lp(adjust(lp_s, pi_old, 1.0), y_s)[0]
        # New Carbon Top-1 method: Per-N calibrated lp + regularized independent EM
        lp_cal = scale_by_TN(lp_s, sz_s, TN)
        pi_new = est_pi_reg(lp_cal)
        sc_new = score_lp(adjust(lp_cal, pi_new, 1.0), y_s)[0]
        diffs.append(sc_new - sc_old)
    diffs = np.array(diffs)
    print(f"200x Skewed-400q Sim: Per-N RegEM vs Old EM: mean={diffs.mean():+.5f}, median={np.median(diffs):+.5f}, p10={np.percentile(diffs, 10):+.5f}, win_rate={(diffs > 0).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
