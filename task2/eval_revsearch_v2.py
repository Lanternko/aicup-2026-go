"""Evaluate E-159v2 Reverse Search (963k pool + R1/R2 + handicap offset + per-N weights
+ landed-game kgft opp-side policy expansion!) via strict 5-fold player-grouped CV on top of t2_28!
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold

ADJ = float(np.exp(-1.0))
M = np.zeros((10, 10), np.float64)
for i in range(10):
    M[i, i] = 1.0
    if i > 0:
        M[i, i - 1] = ADJ
    if i < 9:
        M[i, i + 1] = ADJ


def decide(p):
    return (p @ M).argmax(1)


def score_lp(lp, y):
    p = np.exp(lp - lp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    pred = decide(p)
    sc = M[y, pred].mean()
    nll = -(lp - np.log(np.exp(lp - lp.max(1, keepdims=True)).sum(1, keepdims=True)) - lp.max(1, keepdims=True))
    # simpler exact nll:
    lse = lp.max(1) + np.log(np.exp(lp - lp.max(1, keepdims=True)).sum(1))
    nll = float((lse - lp[np.arange(len(y)), y]).mean())
    return float(sc), nll, pred


def main():
    d = np.load("task2_seq.npz")
    val_rows, val_owner = d["val_rows"], d["val_owner"]
    y = d["val_truth"].astype(int)
    sz = d["val_sizes"].astype(int)
    pl = np.load("task2_player.npy")
    q_pl = np.empty(4000, np.int64)
    for r, o in zip(val_rows, val_owner):
        q_pl[o] = pl[r]

    base_lp = np.load("runs/revsearch_v2/mega_ens6_val.npz")["logp"].astype(np.float64)
    sc0, nll0, _ = score_lp(base_lp, y)
    print(f"Baseline t2_28: score={sc0:.4f} nll={nll0:.4f}", flush=True)
    for n in (5, 10, 15, 20):
        m = sz == n
        s_n, nll_n, _ = score_lp(base_lp[m], y[m])
        print(f"  N={n:>2}: {s_n:.4f} (nll {nll_n:.4f})", flush=True)

    # Empirical opponent->target transition matrix P(target | owner_rank, hd_dir) from training!
    # Also build P(target | owner_rank) from ALL high-conf val hits INSIDE each CV fold (strictly out-of-fold!)
    r1 = dict(np.load("runs/revsearch_v2/rev_val_r1.npz"))
    r2 = dict(np.load("runs/revsearch_v2/rev_val_r2.npz"))

    # Also check landed-game kgft opp-side policy logp from set_pfkfxa.npz!
    # Wait: set_pfkfxa has tr_X (for group==0) and val_X_f0 (for uval, subset of group==1)
    sf = np.load("setkfl/set_pfkfxa.npz")
    tr_rows = sf["tr_rows"]
    # In set_pfkfxa: cols 3..13 = own mean logp (10 ranks), cols 83..93 = opp mean logp (10 ranks)!
    # Verify shapes first
    print(f"set_pfkfxa tr_X={sf['tr_X'].shape}, tr_rows={tr_rows.shape}", flush=True)
    # Build fast lookup row -> opp policy logp (10-d) for all group==0 training rows
    N_all = len(d["label"])
    row_opp_pol = np.full((N_all, 10), np.nan, np.float32)
    # Average opp-side all-phase policy log-probs across the 3 pol models in set_pfkfxa (each 160 cols: own=80, opp=80; first 10 of opp=all-phase!)
    n_pol = int(sf["n_pol"]) if "n_pol" in sf.files else 3
    opp_lp_tr = np.zeros((len(tr_rows), 10), np.float32)
    for k in range(n_pol):
        c0 = 3 + 160 * k + 80
        opp_lp_tr += np.nan_to_num(sf["tr_X"][:, c0:c0 + 10].astype(np.float32), nan=0.0)
    opp_lp_tr /= n_pol
    # Zero-center per row
    opp_lp_tr -= opp_lp_tr.mean(1, keepdims=True)
    row_opp_pol[tr_rows] = opp_lp_tr

    # Build per-question reverse log-likelihood features for a given hit dict + thresholds
    def build_rev_ll(hits, zth=5.5, dmth=0.3, tau_r=1.0, hd_shift=0.5, z_pow=1.0, cap_per_q=25.0):
        q = hits["q_idx"]
        z1, z2 = hits["z1"], hits["z2"]
        dm = z1 - z2
        ork = hits["owner_rank"].astype(np.float64)
        hd = hits["hd"].astype(np.float64)
        # owner_blk = True => owner took Black (weaker side) => opponent (our test player!) is STRONGER (+hd_shift)!
        # owner_blk = False => owner took White (stronger side) => opponent (our test player!) is WEAKER (-hd_shift)!
        ob = hits["black"].astype(bool)
        hd_adj = np.where(hd == 1, np.where(ob, +hd_shift, -hd_shift), 0.0)
        eff_r = np.clip(ork + hd_adj, 0.0, 9.0)

        m = (z1 >= zth) & (dm >= dmth)
        w = np.clip((z1[m] - (zth - 0.5)), 0.1, 4.0) ** z_pow
        qm = q[m]
        er = eff_r[m]

        # Smooth Gaussian/Laplace log-likelihood kernel over ranks 0..9
        ks = np.arange(10, dtype=np.float64)[None, :]  # [1, 10]
        # Log transition kernel: -|k - eff_r| / tau_r (or quadratic)
        kern = -np.abs(ks - er[:, None]) / tau_r
        # Normalize kernel per hit to log-prob
        kern -= np.log(np.exp(kern - kern.max(1, keepdims=True)).sum(1, keepdims=True)) + kern.max(1, keepdims=True)

        ll = np.zeros((4000, 10), np.float64)
        wsum = np.zeros(4000, np.float64)
        np.add.at(ll, qm, kern * w[:, None])
        np.add.at(wsum, qm, w)
        # Sub-linear damping for very high hit counts (many correlated games against same/similar opponents)
        scale = np.where(wsum > 0, np.minimum(wsum, cap_per_q) / np.maximum(wsum, 1e-8), 0.0)
        ll *= scale[:, None]
        # Center per question
        ll -= ll.mean(1, keepdims=True)

        # Also accumulate landed-game kgft opp-side policy logp!
        grow = hits["game_row"][m]
        pol_hit = row_opp_pol[grow]
        ok_p = ~np.isnan(pol_hit[:, 0])
        pol_ll = np.zeros((4000, 10), np.float64)
        pwsum = np.zeros(4000, np.float64)
        if ok_p.any():
            np.add.at(pol_ll, qm[ok_p], pol_hit[ok_p] * w[ok_p, None])
            np.add.at(pwsum, qm[ok_p], w[ok_p])
            pscale = np.where(pwsum > 0, np.sqrt(pwsum) / np.maximum(pwsum, 1e-8), 0.0)
            pol_ll *= pscale[:, None]
            pol_ll -= pol_ll.mean(1, keepdims=True)
        return ll, pol_ll, wsum

    # Strict 5-fold player-grouped CV tuning of (w_r1 by N, w_pol by N, temperature)!
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(base_lp, y, groups=q_pl))

    for name, hits in [("R1 (963k)", r1), ("R2 (+QE)", r2)]:
        print(f"\n=== 5-fold GroupKFold CV: {name} ===", flush=True)
        for zth, dmth, hd_s, cap in [
            (5.5, 0.3, 0.0, 20.0),
            (5.5, 0.3, 0.5, 20.0),
            (5.5, 0.3, 0.5, 8.0),
            (5.8, 0.4, 0.5, 8.0),
            (6.0, 0.5, 0.5, 10.0),
            (6.0, 0.5, 0.5, 6.0),
            (6.5, 0.5, 0.5, 10.0),
        ]:
            ll, pol_ll, wsum = build_rev_ll(hits, zth=zth, dmth=dmth, tau_r=1.0, hd_shift=hd_s, cap_per_q=cap)
            # Tune global w on inner train folds
            oof_lp = np.zeros_like(base_lp)
            oof_lp_perN = np.zeros_like(base_lp)
            oof_lp_pol = np.zeros_like(base_lp)
            ws_chosen = []
            for tr_i, va_i in splits:
                best_w, best_s = 0.0, -1.0
                for w in [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8]:
                    s_tr, _, _ = score_lp(base_lp[tr_i] + w * ll[tr_i], y[tr_i])
                    if s_tr > best_s:
                        best_s, best_w = s_tr, w
                ws_chosen.append(best_w)
                oof_lp[va_i] = base_lp[va_i] + best_w * ll[va_i]

                # Per-N weights
                for n in (5, 10, 15, 20):
                    mtr = tr_i[sz[tr_i] == n]
                    mva = va_i[sz[va_i] == n]
                    bw, bs = 0.0, -1.0
                    for w in [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8]:
                        s_tr, _, _ = score_lp(base_lp[mtr] + w * ll[mtr], y[mtr])
                        if s_tr > bs:
                            bs, bw = s_tr, w
                    oof_lp_perN[mva] = base_lp[mva] + bw * ll[mva]

                    # Also add landed-game kgft opp policy!
                    bw2, bs2 = 0.0, bs
                    for wp in [0.0, 0.2, 0.5, 1.0, 1.5, 2.5, 4.0]:
                        s_tr, _, _ = score_lp(base_lp[mtr] + bw * ll[mtr] + wp * pol_ll[mtr], y[mtr])
                        if s_tr > bs2:
                            bs2, bw2 = s_tr, wp
                    oof_lp_pol[mva] = base_lp[mva] + bw * ll[mva] + bw2 * pol_ll[mva]

            s1, n1, _ = score_lp(oof_lp, y)
            s2, n2, _ = score_lp(oof_lp_perN, y)
            s3, n3, _ = score_lp(oof_lp_pol, y)
            hit_m = wsum > 0
            s_hit0, _, _ = score_lp(base_lp[hit_m], y[hit_m])
            s_hit2, _, _ = score_lp(oof_lp_perN[hit_m], y[hit_m])
            print(f"  Z>={zth:.1f} dm>={dmth:.1f} hd={hd_s:.1f} cap={cap:>4.1f} | "
                  f"global: {s1:.4f} ({s1-sc0:+.4f}, nll {n1:.4f}, w~{np.mean(ws_chosen):.2f}) | "
                  f"perN: {s2:.4f} ({s2-sc0:+.4f}, nll {n2:.4f}, on_hit {s_hit2-s_hit0:+.4f}) | "
                  f"+pol: {s3:.4f} ({s3-sc0:+.4f})", flush=True)


if __name__ == "__main__":
    main()
