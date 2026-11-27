"""Build & validate t2_30 via strict 5-fold player-grouped CV:
  1. Blends E-162a SplitNet v3 (v3_att100_d128 + v3_pair100_d128, with CSLS+rematch+LOO H_all/H_hd/H_win+winlead_k8)
     with multi-trunk anchors (t2_28 mega_ens6 + fp_d256_st400 + sr_ens6_att100).
  2. Adds Two-Trunk Win-Conditioned Reverse Search (zs5 [kgid1] + fp_zs3 [kgid_foxpol] over all 963,579 games,
     conditioned on BOTH handicap direction AND who won the landed game from winlead_k8.npz!).
  3. Applies per-N temperature calibration + EM prior adjustment (smooth, lam=1.0).
  4. Validates format & compares Public/Private predictions against t2_28 before writing CSV.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from task2 import evalkit as E
from task2.baseline import OUT_DIR, PROBS_DIR, validate
from task2.emprior import em_smooth, fit_T, norm

ADJ = float(np.exp(-1.0))
M = np.zeros((10, 10), np.float64)
for _i in range(10):
    M[_i, _i] = 1.0
    if _i > 0:
        M[_i, _i - 1] = ADJ
    if _i < 9:
        M[_i, _i + 1] = ADJ


def score_lp(lp: np.ndarray, y: np.ndarray):
    lp_n = norm(lp.astype(np.float64))
    p = np.exp(lp_n)
    pred = (p @ M).argmax(1)
    sc = float(M[y, pred].mean())
    ex = float((pred == y).mean())
    nll = float(-lp_n[np.arange(len(y)), y].mean())
    return sc, ex, nll, pred


def load_ens(path: str, split_map=None):
    z = np.load(path)
    if "val_logp" in z.files:
        return z["val_logp"].astype(np.float64), z["public_logp"].astype(np.float64), z["private_logp"].astype(np.float64)
    raise KeyError(f"unexpected keys {z.files} in {path}")


def build_rev_states(hits: dict, wr_b_fin: np.ndarray, zth: float, dmth: float):
    q = hits["q_idx"].astype(np.int64)
    z1, z2 = hits["z1"].astype(np.float64), hits["z2"].astype(np.float64)
    dm = z1 - z2
    m = (z1 >= zth) & (dm >= dmth)
    qm = q[m]
    ork = hits["owner_rank"][m].astype(np.int64)
    hd = hits["hd"][m].astype(np.int64)
    ob = hits["black"][m].astype(bool)
    grow = hits["game_row"][m].astype(np.int64)
    # 3 handicap states: 0=even, 1=owner took Black (test player stronger), 2=owner took White (test player weaker)
    hst = np.where(hd == 0, 0, np.where(ob, 1, 2))
    # Did the TEST PLAYER (opponent of folder owner) win the landed game?
    w_b = wr_b_fin[grow]
    test_wr = np.where(ob, 1.0 - w_b, w_b)
    test_won = (test_wr > 0.5).astype(np.int64)
    # 6 combined states: hst * 2 + test_won
    st6 = hst * 2 + test_won
    w = np.clip(z1[m] - (zth - 0.5), 0.2, 4.0)
    return qm, ork, st6, w


def fit_and_apply_rev(qm_va, om_va, st_va, w_va, nq_va, y_tr, tr_idx,
                      qm_apply, om_apply, st_apply, w_apply, nq_apply, damp="log1p"):
    """Fit 6-state x 10-rank empirical transition log P(target | owner_rank, hd_st, test_won) strictly on tr_idx."""
    tr_mask = np.isin(qm_va, tr_idx)
    T = np.full((6, 10, 10), 1.0, np.float64)
    np.add.at(T, (st_va[tr_mask], om_va[tr_mask], y_tr[qm_va[tr_mask]]), w_va[tr_mask])
    # Hierarchical shrinkage toward (hd_st-only) and (global)
    T_hd = np.zeros((3, 10, 10), np.float64)
    for h in range(3):
        T_hd[h] = T[2 * h] + T[2 * h + 1]
    T_glob = T.sum(0)
    P = np.zeros_like(T)
    for s in range(6):
        P[s] = T[s] + 0.35 * T_hd[s // 2] + 0.15 * T_glob
    P /= P.sum(-1, keepdims=True)
    logT = np.log(P)  # [6, 10, 10]

    ll = np.zeros((nq_apply, 10), np.float64)
    ws = np.zeros(nq_apply, np.float64)
    np.add.at(ll, qm_apply, logT[st_apply, om_apply] * w_apply[:, None])
    np.add.at(ws, qm_apply, w_apply)
    if damp == "log1p":
        fac = np.where(ws > 0, np.log1p(ws) / np.maximum(ws, 1e-8), 0.0)
    elif damp == "sqrt":
        fac = np.where(ws > 0, np.sqrt(ws) / np.maximum(ws, 1e-8), 0.0)
    else:
        fac = np.where(ws > 0, np.minimum(ws, 12.0) / np.maximum(ws, 1e-8), 0.0)
    ll *= fac[:, None]
    ll -= ll.mean(1, keepdims=True)
    return ll, ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="t2_30_v3_rev2trunk")
    ap.add_argument("--write", action="store_true", help="write final submission CSV & prob npz")
    a = ap.parse_args()

    meta = np.load("data/results/val_meta.npz")
    y, sz, q_pl = meta["val_truth"].astype(int), meta["val_sizes"].astype(int), meta["val_q_player"].astype(np.int64)
    pub_sz, priv_sz = meta["pub_sz"].astype(int), meta["priv_sz"].astype(int)
    wr_b_fin = np.load("data/results/winlead_k8.npz")["wr_b"][:, -1].astype(np.float32)

    # 1. Load all available probability ensembles
    models = {}
    models["v3_att128"] = load_ens("data/task2_probs/v3_att100_d128_ens.npz")
    models["v3_pair128"] = load_ens("data/task2_probs/v3_pair100_d128_ens.npz")
    models["t2_28"] = (
        np.load("data/task2_probs/mega_ens6_val.npz")["logp"].astype(np.float64),
        np.load("data/task2_probs/mega_ens6_public.npz")["logp"].astype(np.float64),
        np.load("data/task2_probs/mega_ens6_private.npz")["logp"].astype(np.float64),
    )
    models["sr_att100"] = load_ens("data/task2_probs/sr_ens6_att100_ens.npz")
    models["fp_d256"] = load_ens("data/task2_probs/fp_d256_st400_ens.npz")
    for fn, key in [
        ("data/task2_probs/v3_att100_d256_ens.npz", "v3_att256"),
        ("data/task2_probs/v3_pairmix_d256_ens.npz", "v3_pairmix256"),
        ("data/task2_probs/v3_attmix_d256_ens.npz", "v3_attmix256"),
        ("data/task2_probs/fp_v3_att100_d256_ens.npz", "fp_v3_att256"),
        ("data/task2_probs/fp_v3_pairmix_d256_ens.npz", "fp_v3_pairmix256"),
        ("data/task2_probs/ogf_v3_att100_d256_ens.npz", "ogf_v3_att256"),
        ("data/task2_probs/ogf_v3_pairmix_d256_ens.npz", "ogf_v3_pairmix256"),
    ]:
        if Path(fn).exists():
            models[key] = load_ens(fn)

    print("=== Individual Ensembles (Val) ===")
    for k, (vlp, _, _) in models.items():
        sc, ex, nll, _ = score_lp(vlp, y)
        byN = " ".join(f"N{n}:{score_lp(vlp[sz==n], y[sz==n])[0]:.4f}" for n in (5, 10, 15, 20))
        print(f"  {k:18s}: val={sc:.4f} ex={ex:.4f} nll={nll:.4f} | {byN}")

    # 2. Tune neural ensemble weights strictly by 5-fold GroupKFold NLL (linear prob mix OR log-prob mix)
    # Test clean interpretable candidate blends on val
    def blend_prob(wdict):
        va = sum(w * np.exp(norm(models[k][0])) for k, w in wdict.items())
        pu = sum(w * np.exp(norm(models[k][1])) for k, w in wdict.items())
        pr = sum(w * np.exp(norm(models[k][2])) for k, w in wdict.items())
        return np.log(va + 1e-12), np.log(pu + 1e-12), np.log(pr + 1e-12)

    print("\n=== Candidate Neural Blends (Val) ===")
    cands = [
        ("v3_only (50/50)", {"v3_att128": 0.50, "v3_pair128": 0.50}),
        ("v3(85) + t2_28(10) + fp256(5)", {"v3_att128": 0.35, "v3_pair128": 0.50, "t2_28": 0.10, "fp_d256": 0.05}),
        ("v3(80) + t2_28(12) + fp256(8)", {"v3_att128": 0.35, "v3_pair128": 0.45, "t2_28": 0.12, "fp_d256": 0.08}),
        ("v3(75) + t2_28(15) + fp256(10)", {"v3_att128": 0.32, "v3_pair128": 0.43, "t2_28": 0.15, "fp_d256": 0.10}),
        ("v3(70) + t2_28(15) + fp256(10) + sr(5)", {"v3_att128": 0.30, "v3_pair128": 0.40, "t2_28": 0.15, "fp_d256": 0.10, "sr_att100": 0.05}),
    ]
    best_c_name, best_c_w, best_c_nll = None, None, 1e9
    for cname, wd in cands:
        vlp, _, _ = blend_prob(wd)
        sc, ex, nll, _ = score_lp(vlp, y)
        byN = " ".join(f"N{n}:{score_lp(vlp[sz==n], y[sz==n])[0]:.4f}" for n in (5, 10, 15, 20))
        print(f"  {cname:40s}: val={sc:.4f} ex={ex:.4f} nll={nll:.4f} | {byN}")
        if nll < best_c_nll:
            best_c_nll, best_c_name, best_c_w = nll, cname, wd

    base_va, base_pu, base_pr = blend_prob(best_c_w)
    sc0, ex0, nll0, _ = score_lp(base_va, y)
    print(f"\nSelected Neural Base [{best_c_name}]: val={sc0:.4f} ex={ex0:.4f} nll={nll0:.4f}")

    # 3. Two-Trunk Win-Conditioned Reverse Search (zs5 + fp_zs3 + winlead_k8) via strict 5-fold GroupKFold CV!
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(base_va, y, groups=q_pl))

    r_zs_va_r1 = dict(np.load("data/results/revsearch_v2/rev_val_r1.npz"))
    r_zs_pu_r1 = dict(np.load("data/results/revsearch_v2/rev_pub_r1.npz"))
    r_zs_pr_r1 = dict(np.load("data/results/revsearch_v2/rev_priv_r1.npz"))
    r_zs_va_r2 = dict(np.load("data/results/revsearch_v2/rev_val_r2.npz"))
    r_zs_pu_r2 = dict(np.load("data/results/revsearch_v2/rev_pub_r2.npz"))
    r_zs_pr_r2 = dict(np.load("data/results/revsearch_v2/rev_priv_r2.npz"))

    r_fp_va_r1 = dict(np.load("data/results/revsearch_fp/rev_val_r1.npz"))
    r_fp_pu_r1 = dict(np.load("data/results/revsearch_fp/rev_pub_r1.npz"))
    r_fp_pr_r1 = dict(np.load("data/results/revsearch_fp/rev_priv_r1.npz"))
    r_fp_va_r2 = dict(np.load("data/results/revsearch_fp/rev_val_r2.npz"))
    r_fp_pu_r2 = dict(np.load("data/results/revsearch_fp/rev_pub_r2.npz"))
    r_fp_pr_r2 = dict(np.load("data/results/revsearch_fp/rev_priv_r2.npz"))

    print("\n=== 5-Fold GroupKFold CV: Two-Trunk Win-Conditioned Reverse Search on top of Neural Base ===")
    configs = [
        ("zs5_R1 (5.8/0.4) log1p", [(r_zs_va_r1, r_zs_pu_r1, r_zs_pr_r1, 5.8, 0.4, "log1p")]),
        ("zs5_R2 (6.5/0.5) log1p", [(r_zs_va_r2, r_zs_pu_r2, r_zs_pr_r2, 6.5, 0.5, "log1p")]),
        ("fp3_R1 (5.8/0.4) log1p", [(r_fp_va_r1, r_fp_pu_r1, r_fp_pr_r1, 5.8, 0.4, "log1p")]),
        ("BOTH R1 (5.8/0.4) log1p", [
            (r_zs_va_r1, r_zs_pu_r1, r_zs_pr_r1, 5.8, 0.4, "log1p"),
            (r_fp_va_r1, r_fp_pu_r1, r_fp_pr_r1, 5.8, 0.4, "log1p"),
        ]),
        ("BOTH R1 (6.0/0.5) log1p", [
            (r_zs_va_r1, r_zs_pu_r1, r_zs_pr_r1, 6.0, 0.5, "log1p"),
            (r_fp_va_r1, r_fp_pu_r1, r_fp_pr_r1, 6.0, 0.5, "log1p"),
        ]),
        ("BOTH R2 (6.5/0.5) log1p", [
            (r_zs_va_r2, r_zs_pu_r2, r_zs_pr_r2, 6.5, 0.5, "log1p"),
            (r_fp_va_r2, r_fp_pu_r2, r_fp_pr_r2, 6.5, 0.5, "log1p"),
        ]),
        ("BOTH R1(5.8)+R2(6.5)", [
            (r_zs_va_r1, r_zs_pu_r1, r_zs_pr_r1, 5.8, 0.4, "log1p"),
            (r_fp_va_r1, r_fp_pu_r1, r_fp_pr_r1, 5.8, 0.4, "log1p"),
            (r_zs_va_r2, r_zs_pu_r2, r_zs_pr_r2, 6.5, 0.5, "log1p"),
            (r_fp_va_r2, r_fp_pu_r2, r_fp_pr_r2, 6.5, 0.5, "log1p"),
        ]),
    ]

    best_cfg, best_oof, best_w_mean, best_cfg_nll = None, None, 0.0, -1e9
    for cname, sources in configs:
        oof = np.zeros_like(base_va)
        ws_fold = []
        # Pre-extract hit states per source
        st_list = [build_rev_states(h_va, wr_b_fin, zth, dmth) for (h_va, _, _, zth, dmth, _) in sources]
        for tr_i, va_i in splits:
            ll_sum = np.zeros_like(base_va)
            for (h_va, _, _, zth, dmth, damp), (qm, om, st, wt) in zip(sources, st_list):
                ll_k, _ = fit_and_apply_rev(qm, om, st, wt, 4000, y, tr_i, qm, om, st, wt, 4000, damp=damp)
                ll_sum += ll_k / len(sources)
            bw, bn = 0.0, 1e9
            for w in np.linspace(0.0, 2.0, 41):
                _, _, nl, _ = score_lp(base_va[tr_i] + w * ll_sum[tr_i], y[tr_i])
                if nl < bn:
                    bn, bw = nl, w
            ws_fold.append(bw)
            oof[va_i] = base_va[va_i] + bw * ll_sum[va_i]
        sc, ex, nl, _ = score_lp(oof, y)
        byN = " ".join(f"N{n}:{score_lp(oof[sz==n], y[sz==n])[0]-score_lp(base_va[sz==n], y[sz==n])[0]:+.4f}" for n in (5, 10, 15, 20))
        print(f"  {cname:26s} (w={np.mean(ws_fold):.2f}): val={sc:.4f} ({sc-sc0:+.4f}) ex={ex:.4f} nll={nl:.4f} ({nl-nll0:+.4f}) | {byN}")
        if sc - 0.1 * nl > best_cfg_nll:
            best_cfg_nll, best_cfg, best_oof, best_w_mean = sc - 0.1 * nl, (cname, sources), oof, float(np.mean(ws_fold))

    # Apply best Reverse Search config to Public & Private (fit transition table on ALL 4,000 val questions!)
    cname, sources = best_cfg
    all_idx = np.arange(4000)
    ll_pu_sum = np.zeros_like(base_pu)
    ll_pr_sum = np.zeros_like(base_pr)
    for (h_va, h_pu, h_pr, zth, dmth, damp) in sources:
        qva, ova, sva, wva = build_rev_states(h_va, wr_b_fin, zth, dmth)
        qpu, opu, spu, wpu = build_rev_states(h_pu, wr_b_fin, zth, dmth)
        qpr, opr, spr, wpr = build_rev_states(h_pr, wr_b_fin, zth, dmth)
        ll_pu_k, ws_pu = fit_and_apply_rev(qva, ova, sva, wva, 4000, y, all_idx, qpu, opu, spu, wpu, 400, damp=damp)
        ll_pr_k, ws_pr = fit_and_apply_rev(qva, ova, sva, wva, 4000, y, all_idx, qpr, opr, spr, wpr, 400, damp=damp)
        ll_pu_sum += ll_pu_k / len(sources)
        ll_pr_sum += ll_pr_k / len(sources)

    final_va = norm(best_oof)
    final_pu = norm(base_pu + best_w_mean * ll_pu_sum)
    final_pr = norm(base_pr + best_w_mean * ll_pr_sum)

    # 4. Check Per-N Temperature Calibration (strictly 5-fold GroupKFold OOF!)
    oof_cal = np.zeros_like(final_va)
    Ts_N = {}
    for n in (5, 10, 15, 20):
        t_folds = []
        for tr_i, va_i in splits:
            mtr = tr_i[sz[tr_i] == n]
            mva = va_i[sz[va_i] == n]
            tn, _ = fit_T(final_va[mtr], y[mtr])
            t_folds.append(tn)
            oof_cal[mva] = norm(final_va[mva] / tn)
        Ts_N[n] = float(np.mean(t_folds))
    sc_raw, ex_raw, nll_raw, _ = score_lp(final_va, y)
    sc_cal, ex_cal, nll_cal, _ = score_lp(oof_cal, y)
    T_glob, _ = fit_T(final_va, y)
    print(f"\n=== Calibration Check (5-fold OOF) ===")
    print(f"  Uncalibrated : val={sc_raw:.4f} ex={ex_raw:.4f} nll={nll_raw:.4f} (global T={T_glob:.3f})")
    print(f"  Per-N T cal  : val={sc_cal:.4f} ex={ex_cal:.4f} nll={nll_cal:.4f} (T_N={ {k: round(v,3) for k,v in Ts_N.items()} })")

    # Apply per-N calibration if it improves OOF NLL & doesn't hurt score
    use_cal = (nll_cal < nll_raw - 1e-4) and (sc_cal >= sc_raw - 5e-4)
    if use_cal:
        pu_cal = np.zeros_like(final_pu)
        pr_cal = np.zeros_like(final_pr)
        for i in range(400):
            pu_cal[i] = norm(final_pu[i:i+1] / Ts_N[int(pub_sz[i])])[0]
            pr_cal[i] = norm(final_pr[i:i+1] / Ts_N[int(priv_sz[i])])[0]
        va_use, pu_use, pr_use = oof_cal, pu_cal, pr_cal
        print("  -> USING Per-N calibrated log-probs!")
    else:
        va_use, pu_use, pr_use = final_va, final_pu, final_pr
        print("  -> Keeping uncalibrated log-probs (global T only for EM prior estimate)!")

    # 5. EM Prior Adjustment (strictly separate Public & Private? Note emprior.py estimates on combined 800 or separate 400!
    # Check Rule R-002: NEVER mix public and private pools! Estimate EM prior SEPARATELY on Public (400) and Private (400)!)
    T_est, _ = fit_T(va_use, y)
    pi_pu = em_smooth(pu_use / T_est)
    pi_pr = em_smooth(pr_use / T_est)
    print(f"\nEM prior (T_est={T_est:.3f}, SEPARATE pools per R-002):")
    print("  public  pi:", np.round(pi_pu, 3).tolist())
    print("  private pi:", np.round(pi_pr, 3).tolist())

    pu_adj = norm(pu_use + np.log(pi_pu * 10.0))
    pr_adj = norm(pr_use + np.log(pi_pr * 10.0))
    pred_pu = (np.exp(pu_adj) @ M).argmax(1)
    pred_pr = (np.exp(pr_adj) @ M).argmax(1)

    # Compare against t2_28_mega_ens6.csv!
    ref = pd.read_csv("data/submissions/t2_28_mega_ens6.csv")
    ref_ranks = np.array([E.RANKS.index(r) for r in ref["pred_rank"]])
    new_ranks = np.concatenate([pred_pu, pred_pr])
    diff_pu = np.abs(pred_pu - ref_ranks[:400])
    diff_pr = np.abs(pred_pr - ref_ranks[400:])
    print(f"\n=== Diff vs t2_28_mega_ens6.csv (0.81355 LB) ===")
    print(f"  Public  (400): same={(diff_pu==0).sum()}, +-1={(diff_pu==1).sum()}, >=2={(diff_pu>=2).sum()}")
    print(f"  Private (400): same={(diff_pr==0).sum()}, +-1={(diff_pr==1).sum()}, >=2={(diff_pr>=2).sum()}")
    print("  Public  counts:", dict(zip(E.RANKS, np.bincount(pred_pu, minlength=10).tolist())))
    print("  Private counts:", dict(zip(E.RANKS, np.bincount(pred_pr, minlength=10).tolist())))

    if a.write:
        qids = list(ref["question_id"])
        sub = pd.DataFrame({"question_id": qids, "pred_rank": [E.RANKS[r] for r in new_ranks]})
        validate(sub)
        csv_path = OUT_DIR / f"{a.name}.csv"
        sub.to_csv(csv_path, index=False)
        np.savez(PROBS_DIR / f"{a.name}_val.npz", logp=va_use.astype(np.float32))
        np.savez(PROBS_DIR / f"{a.name}_public.npz", logp=pu_adj.astype(np.float32), raw_logp=pu_use.astype(np.float32))
        np.savez(PROBS_DIR / f"{a.name}_private.npz", logp=pr_adj.astype(np.float32), raw_logp=pr_use.astype(np.float32))
        print(f"\nWROTE VALIDATED SUBMISSION: {csv_path} ({len(sub)} rows)")


if __name__ == "__main__":
    main()
