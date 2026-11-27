"""E-164: Non-redundant discriminative per-game move features (polfeat_v2.py) extracted directly from
existing `kgft` `moves_own.npz` / `moves_opp.npz` files (0 GPU hours, ~2 min CPU!).

Fixes the 50% linear redundancy in `polfeat.py` (`mean(L - mean(L)) == mean(L) - mean(mean(L))`) and adds:
  1. Bounded per-move rank posterior mean(softmax(L / tau)) for tau=0.5 & tau=1.5 (immune to ko outliers!)
  2. Critical-move std-weighted relative log-prob sum_t(std_r(L_t) * rel_t) / sum_t(std_r(L_t))
     (focuses on the ~15% of moves where adjacent ranks A/1D/2D/3D actually disagree!)
  3. Midgame (turns 40..140) critical-move std-weighted relative log-prob
  4. Per-game blunder / consistency statistics:
     mean/std of max_r(L_t), blunder rates (max_r(L_t) < -3.0 and < -5.0),
     mean(std_r(L_t)) (position discriminability), and mean/std of per-move expected rank E_r[softmax(L_t)]!

Outputs `setkfl/polfeat_v2.npz` in standard `--extra` format (tr_E, val_E_f0, val_E_f1, te_E_f0, te_E_f1),
averaging across multiple 2-fold OOF kgft runs (e.g. kfl, kfx, kfm, kfox)!
"""
from __future__ import annotations

import argparse
import time
import numpy as np


def extract_one_side(z: dict, rows_wanted: np.ndarray, is_own_file: bool, chunk: int = 25000) -> np.ndarray:
    """Extract 47 non-redundant discriminative features per game for one side (own or opp)."""
    rows_z = z["rows"]
    o = np.argsort(rows_z)
    pos = o[np.searchsorted(rows_z[o], rows_wanted)]
    assert np.array_equal(rows_z[pos], rows_wanted), "row mismatch in moves npz"

    off = z["offsets"]
    logp_all = z["logp"]
    turn_all = z["turn"]
    blk_all = z["black"]
    ks = np.arange(10, dtype=np.float32)[None, :]

    outs = []
    for s0 in range(0, len(pos), chunk):
        idx = pos[s0:s0 + chunk]
        G = len(idx)
        n = off[idx + 1] - off[idx]
        g = np.repeat(np.arange(G, dtype=np.int32), n)
        src = np.concatenate([np.arange(off[i], off[i + 1], dtype=np.int64) for i in idx])
        L = logp_all[src].astype(np.float32)       # [M, 10]
        t = turn_all[src].astype(np.int32)
        own = (t % 2 == 0) == blk_all[idx][g].astype(bool)
        m_side = own if is_own_file else (~own)

        L = L[m_side]
        t = t[m_side]
        g = g[m_side]

        # Per-move quantities
        L_max = L.max(1)                           # [M']
        L_mean = L.mean(1, keepdims=True)
        rel = L - L_mean                           # [M', 10]
        L_std = rel.std(1)                         # [M'] rank-disagreement weight!

        # Bounded softmax posteriors at tau=0.5 and tau=1.5
        def soft_tau(tau):
            x = (L - L_max[:, None]) / tau
            e = np.exp(np.clip(x, -30.0, 0.0))
            return e / np.maximum(e.sum(1, keepdims=True), 1e-8)

        p05 = soft_tau(0.5)                        # [M', 10] sharp posterior
        p15 = soft_tau(1.5)                        # [M', 10] smooth posterior
        er15 = (p15 * ks).sum(1)                   # [M'] per-move expected rank

        cnt = np.bincount(g, minlength=G).astype(np.float32)
        cnt_safe = np.maximum(cnt, 1.0)
        wsum = np.bincount(g, weights=L_std, minlength=G).astype(np.float32)
        wsum_safe = np.maximum(wsum, 1e-6)

        # 1. Bounded softmax means (20 dims)
        mp05 = np.zeros((G, 10), np.float32)
        mp15 = np.zeros((G, 10), np.float32)
        np.add.at(mp05, g, p05)
        np.add.at(mp15, g, p15)
        mp05 /= cnt_safe[:, None]
        mp15 /= cnt_safe[:, None]

        # 2. Critical-move std-weighted rel logp (all game, 10 dims)
        wrel = np.zeros((G, 10), np.float32)
        np.add.at(wrel, g, rel * L_std[:, None])
        wrel /= wsum_safe[:, None]

        # 3. Midgame (40 <= t < 140) std-weighted rel logp (10 dims)
        mmid = (t >= 40) & (t < 140)
        wmid = np.zeros((G, 10), np.float32)
        wsum_m = np.bincount(g[mmid], weights=L_std[mmid], minlength=G).astype(np.float32)
        np.add.at(wmid, g[mmid], rel[mmid] * L_std[mmid, None])
        wmid = np.where(wsum_m[:, None] > 1e-6, wmid / np.maximum(wsum_m[:, None], 1e-6), wrel)

        # 4. Blunder & consistency scalars (7 dims)
        lm_mean = np.bincount(g, weights=L_max, minlength=G).astype(np.float32) / cnt_safe
        lm_sq = np.bincount(g, weights=L_max * L_max, minlength=G).astype(np.float32) / cnt_safe
        lm_std = np.sqrt(np.maximum(lm_sq - lm_mean * lm_mean, 0.0))
        bl3 = np.bincount(g, weights=(L_max < -3.0).astype(np.float32), minlength=G).astype(np.float32) / cnt_safe
        bl5 = np.bincount(g, weights=(L_max < -5.0).astype(np.float32), minlength=G).astype(np.float32) / cnt_safe
        sd_mean = wsum / cnt_safe
        er_mean = np.bincount(g, weights=er15, minlength=G).astype(np.float32) / cnt_safe
        er_sq = np.bincount(g, weights=er15 * er15, minlength=G).astype(np.float32) / cnt_safe
        er_std = np.sqrt(np.maximum(er_sq - er_mean * er_mean, 0.0))

        block = np.hstack([
            mp05, mp15, wrel, wmid,
            np.column_stack([lm_mean, lm_std, bl3, bl5, sd_mean, er_mean / 9.0, er_std / 3.0]),
        ])
        block[cnt == 0] = 0.0
        outs.append(np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
    return np.vstack(outs)


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="comma list of f0:f1 run dirs, e.g. runs/kfl0:runs/kfl1,runs/kfx0:runs/kfx1")
    ap.add_argument("--seq", default="task2_seq.npz")
    ap.add_argument("--set", default="setkfl/set_pfkfla.npz")
    ap.add_argument("--out", default="setkfl/polfeat_v2.npz")
    a = ap.parse_args()

    s = np.load(a.seq)
    sf = np.load(a.set)
    tr_rows = sf["tr_rows"]
    uval = np.unique(s["val_rows"])
    te_rows = sf["te_rows"]

    pairs = [p.split(":") for p in a.pairs.split(",") if ":" in p]
    M = len(pairs)
    tr_acc, va0_acc, va1_acc, te0_acc, te1_acc = None, None, None, None, None

    for d0, d1 in pairs:
        t1 = time.time()
        # For training rows: fold 0 (moves in d0) covers excluded fold 0, fold 1 (moves in d1) covers fold 1!
        for side_idx, (fname, is_own) in enumerate([("moves_own.npz", True), ("moves_opp.npz", False)]):
            z0 = dict(np.load(f"{d0}/{fname}"))
            z1 = dict(np.load(f"{d1}/{fname}"))
            # Split tr_rows into those in z0 vs z1
            r0_set = set(z0["rows"].tolist())
            in0 = np.array([r in r0_set for r in tr_rows], dtype=bool)
            assert (in0 | np.isin(tr_rows, z1["rows"])).all(), f"missing tr_rows in {d0}/{d1}"
            tr_f = np.empty((len(tr_rows), 47), np.float32)
            tr_f[in0] = extract_one_side(z0, tr_rows[in0], is_own)
            tr_f[~in0] = extract_one_side(z1, tr_rows[~in0], is_own)
            va0_f = extract_one_side(z0, uval, is_own)
            va1_f = extract_one_side(z1, uval, is_own)
            te0_f = extract_one_side(z0, te_rows, is_own)
            te1_f = extract_one_side(z1, te_rows, is_own)
            if side_idx == 0:
                tr_p, va0_p, va1_p, te0_p, te1_p = tr_f, va0_f, va1_f, te0_f, te1_f
            else:
                tr_p = np.hstack([tr_p, tr_f])
                va0_p = np.hstack([va0_p, va0_f])
                va1_p = np.hstack([va1_p, va1_f])
                te0_p = np.hstack([te0_p, te0_f])
                te1_p = np.hstack([te1_p, te1_f])
        # Also append own - opp difference of key features (p05, p15, wrel, er_mean = 31 dims -> total 47+47+31 = 125 dims!)
        def add_diff(X):
            own_x, opp_x = X[:, :47], X[:, 47:]
            diff = np.hstack([own_x[:, :30] - opp_x[:, :30], (own_x[:, 45:46] - opp_x[:, 45:46])])
            return np.hstack([X, diff])
        tr_p, va0_p, va1_p, te0_p, te1_p = map(add_diff, (tr_p, va0_p, va1_p, te0_p, te1_p))

        tr_acc = tr_p if tr_acc is None else (tr_acc + tr_p)
        va0_acc = va0_p if va0_acc is None else (va0_acc + va0_p)
        va1_acc = va1_p if va1_acc is None else (va1_acc + va1_p)
        te0_acc = te0_p if te0_acc is None else (te0_acc + te0_p)
        te1_acc = te1_p if te1_acc is None else (te1_acc + te1_p)
        print(f"Processed pair {d0}:{d1} ({tr_p.shape}) in {time.time()-t1:.1f}s", flush=True)

    np.savez(
        a.out,
        tr_E=(tr_acc / M).astype(np.float16),
        val_E_f0=(va0_acc / M).astype(np.float16),
        val_E_f1=(va1_acc / M).astype(np.float16),
        te_E_f0=(te0_acc / M).astype(np.float16),
        te_E_f1=(te1_acc / M).astype(np.float16),
    )
    print(f"Wrote {a.out}: {(tr_acc / M).shape} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
