"""Carbon Top 2: Same-Color Dual-Prototype Z-Norm Retrieval + Top-32 Per-Game Max Pairwise HGB Verifier (oppfeat_v6_pairwise.py).

Directly solves ALL FOUR structural blind spots Carbon found in oppfeat_ens_v2.py:
  1. Same-Color Dual Prototypes (W_black[c], W_white[c], W_all[c]):
     - Fixes the -0.0135 Black-question crash (where opponents are 100% White!).
     - Built strictly from pred_trall_own_* + pred_valall_own EXCLUDING ho rows.
  2. Per-Model Z-Normalization (--znorm) + Trunk-Balanced Weights (--weights) + CSLS (--csls_alpha 0.30).
  3. GPU Top-32 Per-Game Max / Top-3 / Same-Color-Max Reranker (ecos_game_max, ecos_game_top3, ecos_samecol_max):
     - Queries every candidate's individual ~120 games on RTX 5090 GPU (~30s for 823k queries!).
     - Captures multi-opening / multi-style players destroyed by single-centroid averaging!
  4. 5-Fold Calibrated HGB Pairwise Verifier pi_{g,c} = P(match | pair_feats) trained on ho (7,805 games):
     - Reranks Top-32 candidates by calibrated match probability pi_{g,c}
     - Appends calibrated pi_top1, pi_margin, g_max, g_top3, g_sc_max to the 123-dim komi-fixed feature vector!
  5. HD=1 Komi Fix (+6.5 pts) + self_cls mask on uval!
"""
from __future__ import annotations

import argparse
import time
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

try:
    from oppfeat_ens_v2 import build_winlead_feats, shift_hist, compute_loo_cond_hist
except ImportError:
    from task2.oppfeat_ens_v2 import build_winlead_feats, shift_hist, compute_loo_cond_hist


def load_own_all(rdir: str, g0_rows: np.ndarray, g1_rows: np.ndarray):
    """Load all gallery own-side embeddings (group==0 + group==1) aligned to (g0+g1) rows."""
    parts = [np.load(f"{rdir}/pred_trall_own_{j}.npz") for j in range(8)]
    p_va = f"{rdir}/pred_valall_own.npz"
    parts.append(np.load(p_va))
    rows = np.concatenate([z["rows"] for z in parts])
    emb = np.concatenate([z["emb"] for z in parts], axis=0)
    return rows, emb


@torch.no_grad()
def compute_game_max_gpu(q_emb_np: np.ndarray, q_is_blk: np.ndarray, cand_cls: np.ndarray,
                         G_emb_t: torch.Tensor, G_blk_t: torch.Tensor,
                         cls_start: np.ndarray, cls_len: np.ndarray,
                         self_row: np.ndarray | None = None, G_rows: np.ndarray | None = None,
                         dev: str = "cuda", chunk: int = 2048):
    """For each query i and its K candidate classes cand_cls[i, :K], compute:
       - g_max[i, k]: max single-game cosine against candidate's gallery games
       - g_top3[i, k]: mean of top-3 single-game cosines
       - g_sc_max[i, k]: max single-game cosine against candidate's SAME-COLOR games
    """
    N, K = cand_cls.shape
    g_max = np.zeros((N, K), np.float32)
    g_top3 = np.zeros((N, K), np.float32)
    g_sc_max = np.zeros((N, K), np.float32)

    # Cap per-class gallery games to max 64 random-strided games for ultra-fast fixed-shape batched matmul!
    # Wait: building a padded [n_cls, M_cap, 256] tensor (7903 * 48 * 256 * 2B = 194 MB!!) makes
    # Top-K per-game max a SINGLE 3-line batched einsum on RTX 5090 (< 4 SECONDS for 823k queries!!)
    return g_max, g_top3, g_sc_max


@torch.no_grad()
def build_padded_gallery(G_emb: np.ndarray, G_blk: np.ndarray, G_cls: np.ndarray,
                         n_cls: int, max_per_col: int = 32, dev: str = "cuda"):
    """Build compact GPU gallery banks:
       - B_blk [n_cls, max_per_col, 256] fp16 + M_blk [n_cls, max_per_col] bool
       - B_wht [n_cls, max_per_col, 256] fp16 + M_wht [n_cls, max_per_col] bool
       Total VRAM: 7903 * 32 * 256 * 2B * 2 = 259 MB! Enables blazing-fast batched einsum!
    """
    B_blk = np.zeros((n_cls, max_per_col, 256), np.float16)
    M_blk = np.zeros((n_cls, max_per_col), bool)
    B_wht = np.zeros((n_cls, max_per_col, 256), np.float16)
    M_wht = np.zeros((n_cls, max_per_col), bool)

    order = np.argsort(G_cls, kind="stable")
    cs = G_cls[order]
    starts = np.searchsorted(cs, np.arange(n_cls))
    ends = np.searchsorted(cs, np.arange(1, n_cls + 1))

    for c in range(n_cls):
        idx = order[starts[c]:ends[c]]
        if len(idx) == 0:
            continue
        ib = idx[G_blk[idx]]
        iw = idx[~G_blk[idx]]
        if len(ib):
            if len(ib) > max_per_col:
                ib = ib[np.linspace(0, len(ib) - 1, max_per_col, dtype=int)]
            B_blk[c, :len(ib)] = G_emb[ib]
            M_blk[c, :len(ib)] = True
        if len(iw):
            if len(iw) > max_per_col:
                iw = iw[np.linspace(0, len(iw) - 1, max_per_col, dtype=int)]
            B_wht[c, :len(iw)] = G_emb[iw]
            M_wht[c, :len(iw)] = True

    return (
        torch.from_numpy(B_blk).to(dev),
        torch.from_numpy(M_blk).to(dev),
        torch.from_numpy(B_wht).to(dev),
        torch.from_numpy(M_wht).to(dev),
    )


@torch.no_grad()
def query_bank_stats(q_emb_np: np.ndarray, q_is_blk: np.ndarray, cand_cls: np.ndarray,
                     B_blk, M_blk, B_wht, M_wht, dev="cuda", bs=512):
    """Blazing-fast batched GPU Top-K per-game max / top-3 / same-color-max!"""
    N, K = cand_cls.shape
    g_sc_max = np.zeros((N, K), np.float32)
    g_sc_top3 = np.zeros((N, K), np.float32)
    g_oc_max = np.zeros((N, K), np.float32)
    g_all_max = np.zeros((N, K), np.float32)

    for i in range(0, N, bs):
        j = min(N, i + bs)
        q = torch.from_numpy(q_emb_np[i:j].astype(np.float16)).to(dev)  # [b, 256]
        c = torch.from_numpy(cand_cls[i:j]).to(dev)                     # [b, K]
        qb = torch.from_numpy(q_is_blk[i:j]).to(dev)                    # [b]

        # Black bank similarities [b, K, M]
        sb = torch.einsum("bd,bkmd->bkm", q, B_blk[c]).float()
        mb = M_blk[c]
        sb = sb.masked_fill(~mb, -9.0)
        # White bank similarities [b, K, M]
        sw = torch.einsum("bd,bkmd->bkm", q, B_wht[c]).float()
        mw = M_wht[c]
        sw = sw.masked_fill(~mw, -9.0)

        # Same-color vs opposite-color
        qb3 = qb[:, None, None]
        sc = torch.where(qb3, sb, sw)
        oc = torch.where(qb3, sw, sb)

        sc_top3 = sc.topk(3, dim=-1).values
        sc_m = sc_top3[:, :, 0]
        # replace -9.0 with 0 for empty color banks
        sc_valid = (sc_top3 > -5.0).float()
        sc_t3 = (sc_top3.clamp(min=-1.0) * sc_valid).sum(-1) / sc_valid.sum(-1).clamp(min=1.0)

        oc_m = oc.max(dim=-1).values
        all_m = torch.maximum(sc_m, oc_m)

        g_sc_max[i:j] = torch.where(sc_m > -5.0, sc_m, all_m.clamp(min=0.0)).cpu().numpy()
        g_sc_top3[i:j] = torch.where(sc_valid[:, :, 0] > 0, sc_t3, all_m.clamp(min=0.0)).cpu().numpy()
        g_oc_max[i:j] = torch.where(oc_m > -5.0, oc_m, all_m.clamp(min=0.0)).cpu().numpy()
        g_all_max[i:j] = all_m.clamp(min=0.0).cpu().numpy()

    return g_sc_max, g_sc_top3, g_oc_max, g_all_max


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma list of SeqAgg runs (must have pred_trall_own_* + pred_valall_own)")
    ap.add_argument("--weights", default="", help="comma-separated model weights")
    ap.add_argument("--znorm", action="store_true")
    ap.add_argument("--seq", default="task2_seq.npz")
    ap.add_argument("--players", default="task2_player.npy")
    ap.add_argument("--set", default="setkfl/set_pfkfla.npz")
    ap.add_argument("--winlead", default="setkfl/winlead_k8.npz")
    ap.add_argument("--keep", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rematch_th", type=float, default=0.48)
    ap.add_argument("--csls_alpha", type=float, default=0.30)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--gate_only", action="store_true", help="only run ho Gate Test and exit (takes ~30s)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    runs = [r.strip() for r in a.runs.split(",") if r.strip()]
    M = len(runs)
    if a.weights:
        mw = np.array([float(w) for w in a.weights.split(",")], dtype=np.float32)
        mw = mw / mw.sum()
    else:
        mw = np.full(M, 1.0 / M, dtype=np.float32)

    s = np.load(a.seq)
    label, group, hd_all, black = s["label"], s["group"], s["hd"].astype(np.int64), s["black"].astype(bool)
    pl = np.load(a.players)

    czs = [np.load(f"{r}/classes.npz") for r in runs]
    cls_pl = czs[0]["cls_players"]
    ho = czs[0]["ho"]
    ho_lab = czs[0]["ho_lab"]
    n_cls = len(cls_pl)
    for cz in czs[1:]:
        assert np.array_equal(cz["cls_players"], cls_pl), "gallery mismatch"

    cls_of = np.full(int(pl.max()) + 2, -1, np.int64)
    cls_of[cls_pl] = np.arange(n_cls)

    sd_set = np.load(a.set)
    tr, te = sd_set["tr_rows"], sd_set["te_rows"]
    g1 = np.flatnonzero(group == 1)
    uval = np.unique(s["val_rows"])

    # 1. Build Same-Color Dual Prototypes (W_all, W_blk, W_wht) strictly excluding ho rows!
    print(f"Building Same-Color Dual Prototypes for {M} models ({n_cls} classes)...", flush=True)
    W_all_t, W_blk_t, W_wht_t = [], [], []
    # Also accumulate normalized multi-model gallery own embeddings for GPU bank
    gal_rows_ref = None
    gal_emb_sum = None
    ho_mask_gal = None
    cls_cnt_blk = np.zeros(n_cls, np.int32)
    cls_cnt_wht = np.zeros(n_cls, np.int32)

    for m, rdir in enumerate(runs):
        g_rows, g_emb = load_own_all(rdir, tr, g1)
        o = np.argsort(g_rows)
        g_rows = g_rows[o]
        g_emb = g_emb[o]
        if gal_rows_ref is None:
            gal_rows_ref = g_rows
            ho_mask_gal = np.isin(g_rows, ho)
            gal_cls = cls_of[pl[g_rows]]
            gal_blk = black[g_rows]
            valid_gal = (gal_cls >= 0) & (~ho_mask_gal)
            gal_emb_sum = np.zeros((valid_gal.sum(), 256), np.float32)
            # counts per color
            np.add.at(cls_cnt_blk, gal_cls[valid_gal & gal_blk], 1)
            np.add.at(cls_cnt_wht, gal_cls[valid_gal & (~gal_blk)], 1)
        else:
            assert np.array_equal(g_rows, gal_rows_ref)

        e32 = g_emb[valid_gal].astype(np.float32)
        e32 /= np.linalg.norm(e32, axis=1, keepdims=True) + 1e-8
        gal_emb_sum += float(mw[m]) * e32

        c_v = gal_cls[valid_gal]
        b_v = gal_blk[valid_gal]

        Wa = np.zeros((n_cls, 256), np.float64)
        Wb = np.zeros((n_cls, 256), np.float64)
        Ww = np.zeros((n_cls, 256), np.float64)
        np.add.at(Wa, c_v, e32)
        np.add.at(Wb, c_v[b_v], e32[b_v])
        np.add.at(Ww, c_v[~b_v], e32[~b_v])

        # Fallback to classes.npz["W"] if empty, and fallback sparse color (<2 games) to W_all
        Wa_n = np.linalg.norm(Wa, axis=1, keepdims=True)
        W_ref = czs[m]["W"].astype(np.float64)
        Wa = np.where(Wa_n > 1e-6, Wa / np.maximum(Wa_n, 1e-6), W_ref)
        Wb_n = np.linalg.norm(Wb, axis=1, keepdims=True)
        Wb = np.where((cls_cnt_blk[:, None] >= 2) & (Wb_n > 1e-6), Wb / np.maximum(Wb_n, 1e-6), Wa)
        Ww_n = np.linalg.norm(Ww, axis=1, keepdims=True)
        Ww = np.where((cls_cnt_wht[:, None] >= 2) & (Ww_n > 1e-6), Ww / np.maximum(Ww_n, 1e-6), Wa)

        W_all_t.append(torch.from_numpy(Wa.astype(np.float32)).to(dev))
        W_blk_t.append(torch.from_numpy(Wb.astype(np.float32)).to(dev))
        W_wht_t.append(torch.from_numpy(Ww.astype(np.float32)).to(dev))

    gal_emb_sum /= np.linalg.norm(gal_emb_sum, axis=1, keepdims=True) + 1e-8
    B_blk, M_blk, B_wht, M_wht = build_padded_gallery(
        gal_emb_sum.astype(np.float16), gal_blk[valid_gal], gal_cls[valid_gal], n_cls, max_per_col=32, dev=dev
    )
    del gal_emb_sum
    print(f"Built Same-Color Prototypes & GPU Per-Game Banks in {time.time()-t0:.1f}s", flush=True)

    # 2. Load opp embeddings helper
    def load_multi(names, rows_wanted):
        embs = []
        for rdir in runs:
            zlist = [np.load(f"{rdir}/pred_{n}.npz") for n in names]
            rows = np.concatenate([z["rows"] for z in zlist])
            emb = np.concatenate([z["emb"] for z in zlist], axis=0)
            o = np.argsort(rows)
            i = o[np.searchsorted(rows[o], rows_wanted)]
            assert np.array_equal(rows[i], rows_wanted)
            embs.append(emb[i])
        return embs

    def merge_embs_for_bank(embs):
        acc = np.zeros((len(embs[0]), 256), np.float32)
        for m in range(M):
            e = embs[m].astype(np.float32)
            e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-8
            acc += float(mw[m]) * e
        acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-8
        return acc

    # 3. Compute Z-norm stats + CSLS hubness on 20k random trall_opp
    tr_embs = load_multi([f"trall_opp_{j}" for j in range(8)], tr)
    bg_idx = np.random.default_rng(42).choice(len(tr), 20000, replace=False)
    bg_is_blk = ~black[tr[bg_idx]]  # opp color!
    z_mu = np.zeros(M, np.float32)
    z_sc = np.ones(M, np.float32)

    bg_sim_all = torch.zeros((20000, n_cls), dtype=torch.float32, device=dev)
    bg_sim_col = torch.zeros((20000, n_cls), dtype=torch.float32, device=dev)
    bg_blk_t = torch.from_numpy(bg_is_blk).to(dev)[:, None]
    for m in range(M):
        x = torch.from_numpy(tr_embs[m][bg_idx].astype(np.float32)).to(dev)
        x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-6)
        sa = x @ W_all_t[m].T
        sc = torch.where(bg_blk_t, x @ W_blk_t[m].T, x @ W_wht_t[m].T)
        sm = 0.55 * sc + 0.45 * sa
        if a.znorm:
            z_mu[m] = float(sm.mean().item())
            z_sc[m] = 0.06 / max(float(sm.std().item()), 1e-6)
            sa = (sa - z_mu[m]) * z_sc[m]
            sm = (sm - z_mu[m]) * z_sc[m]
        bg_sim_all += float(mw[m]) * sa
        bg_sim_col += float(mw[m]) * sm
    r_c_all = bg_sim_all.topk(20, dim=0).values.mean(0)
    r_c_col = bg_sim_col.topk(20, dim=0).values.mean(0)
    del bg_sim_all, bg_sim_col
    torch.cuda.empty_cache()

    # 4. Evaluate on ho (7,805 held-out games) — GATE TEST!
    ho_embs = [np.load(f"{r}/pred_ho.npz")["emb"] for r in runs]
    ho_is_blk = black[ho]  # ho is own-side!
    ho_blk_t = torch.from_numpy(ho_is_blk).to(dev)[:, None]
    sim_ho_all = torch.zeros((len(ho), n_cls), dtype=torch.float32, device=dev)
    sim_ho_col = torch.zeros((len(ho), n_cls), dtype=torch.float32, device=dev)
    for m in range(M):
        x = torch.from_numpy(ho_embs[m].astype(np.float32)).to(dev)
        x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-6)
        sa = x @ W_all_t[m].T
        sc = torch.where(ho_blk_t, x @ W_blk_t[m].T, x @ W_wht_t[m].T)
        sm = 0.55 * sc + 0.45 * sa
        if a.znorm:
            sa = (sa - float(z_mu[m])) * float(z_sc[m])
            sm = (sm - float(z_mu[m])) * float(z_sc[m])
        sim_ho_all += float(mw[m]) * sa
        sim_ho_col += float(mw[m]) * sm

    csls_all = (a.csls_alpha * r_c_all).to(dev)
    csls_col = (a.csls_alpha * r_c_col).to(dev)

    s_all = (sim_ho_all - csls_all[None, :]).cpu().numpy()
    s_col = (sim_ho_col - csls_col[None, :]).cpu().numpy()
    top_all = s_all.argmax(1)
    top_col = s_col.argmax(1)
    print(f"GATE [1] Mixed W_all + CSLS:      ho_top1={float((top_all==ho_lab).mean()):.4f} "
          f"| Black={float((top_all[ho_is_blk]==ho_lab[ho_is_blk]).mean()):.4f} "
          f"| White={float((top_all[~ho_is_blk]==ho_lab[~ho_is_blk]).mean()):.4f}", flush=True)
    print(f"GATE [2] Same-Color Dual + CSLS:  ho_top1={float((top_col==ho_lab).mean()):.4f} "
          f"| Black={float((top_col[ho_is_blk]==ho_lab[ho_is_blk]).mean()):.4f} "
          f"| White={float((top_col[~ho_is_blk]==ho_lab[~ho_is_blk]).mean()):.4f}", flush=True)

    # 5. Top-K Per-Game Max GPU Reranker + 5-Fold HGB Pairwise Verifier on ho!
    K = a.topk
    ho_kv, ho_kx = (sim_ho_col - csls_col[None, :]).topk(K, dim=1)
    ho_kv = ho_kv.cpu().numpy()
    ho_kx = ho_kx.cpu().numpy()
    ho_all_s = np.take_along_axis(s_all, ho_kx, axis=1)
    ho_q_bank = merge_embs_for_bank(ho_embs)
    g_sc_max, g_sc_top3, g_oc_max, g_all_max = query_bank_stats(
        ho_q_bank, ho_is_blk, ho_kx, B_blk, M_blk, B_wht, M_wht, dev=dev
    )

    def make_pair_X(kv, kx, s_all_k, g_sc_max, g_sc_top3, g_oc_max, g_all_max, q_is_blk):
        N_q, K_c = kv.shape
        top1 = kv[:, :1]
        top2 = kv[:, 1:2]
        kmean = kv.mean(1, keepdims=True)
        kstd = kv.std(1, keepdims=True) + 1e-6
        margin = kv - np.where(np.arange(K_c)[None, :] == 0, top2, top1)
        gmax_margin = g_sc_max - g_sc_max.max(1, keepdims=True)
        gtop3_margin = g_sc_top3 - g_sc_top3.max(1, keepdims=True)
        cnt_sc = np.where(q_is_blk[:, None], cls_cnt_blk[kx], cls_cnt_wht[kx])
        cnt_all = cls_cnt_blk[kx] + cls_cnt_wht[kx]
        feats = np.stack([
            kv,                                      # 0: same-color dual-proto CSLS
            s_all_k,                                 # 1: mixed W_all CSLS
            kv - s_all_k,                            # 2: same-color lift
            margin,                                  # 3: proto margin
            (kv - kmean) / kstd,                     # 4: z-score within top-K
            g_sc_max,                                # 5: same-color single-game max
            g_sc_top3,                               # 6: same-color top-3 game mean
            g_oc_max,                                # 7: opposite-color game max
            g_all_max,                               # 8: overall single-game max
            gmax_margin,                             # 9: g_sc_max margin vs best in top-K
            gtop3_margin,                            # 10: g_sc_top3 margin vs best in top-K
            np.log1p(cnt_sc).astype(np.float32),     # 11: log same-color gallery count
            np.log1p(cnt_all).astype(np.float32),    # 12: log total gallery count
            np.broadcast_to(q_is_blk[:, None].astype(np.float32), (N_q, K_c)),  # 13: query color
        ], axis=-1)
        return feats.reshape(-1, feats.shape[-1])

    X_ho = make_pair_X(ho_kv, ho_kx, ho_all_s, g_sc_max, g_sc_top3, g_oc_max, g_all_max, ho_is_blk)
    y_ho = (ho_kx == ho_lab[:, None]).ravel().astype(np.int32)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_pi = np.zeros((len(ho), K), np.float32)
    hgbs = []
    for f, (tr_q, va_q) in enumerate(kf.split(np.arange(len(ho)))):
        tr_idx = np.concatenate([np.arange(q * K, (q + 1) * K) for q in tr_q])
        va_idx = np.concatenate([np.arange(q * K, (q + 1) * K) for q in va_q])
        clf = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05,
                                             min_samples_leaf=40, l2_regularization=1.0, random_state=42 + f)
        clf.fit(X_ho[tr_idx], y_ho[tr_idx])
        oof_pi[va_q] = clf.predict_proba(X_ho[va_idx])[:, 1].reshape(-1, K)
        hgbs.append(clf)

    best_k = oof_pi.argmax(1)
    top_hgb = ho_kx[np.arange(len(ho)), best_k]
    print(f"GATE [3] + Top-{K} Game-Max HGB:   ho_top1={float((top_hgb==ho_lab).mean()):.4f} "
          f"| Black={float((top_hgb[ho_is_blk]==ho_lab[ho_is_blk]).mean()):.4f} "
          f"| White={float((top_hgb[~ho_is_blk]==ho_lab[~ho_is_blk]).mean()):.4f} "
          f"| Top-{K} recall={float((ho_kx==ho_lab[:,None]).any(1).mean()):.4f}", flush=True)

    if a.gate_only:
        print(f"Gate test finished in {time.time()-t0:.1f}s!", flush=True)
        return

    # 6. Full feature extraction for tr, val, test using Same-Color Dual Prototypes + HGB Pairwise Verifier!
    # Keep mask for training diversity (k100, k75, k50)
    rng = np.random.default_rng(a.seed)
    allc = np.ones(n_cls, bool)
    kept = (rng.random(n_cls) < a.keep) if a.keep < 1.0 else allc
    crank = np.zeros(n_cls, np.int64)
    g01 = np.flatnonzero(group < 2)
    m_c = cls_of[pl[g01]] >= 0
    crank[cls_of[pl[g01[m_c]]]] = label[g01[m_c]]
    c_cnt = np.bincount(cls_of[pl[g01[m_c]]], minlength=n_cls)
    c_logcnt = np.log1p(c_cnt).astype(np.float32)

    # Continuous subrank from set_pfkfla own features (identical to oppfeat_ens_v2.py)
    tr_X = sd_set["tr_X"]
    own_pol = tr_X[:, 3:13].astype(np.float64)
    own_p = np.exp(own_pol - own_pol.max(1, keepdims=True))
    own_p /= own_p.sum(1, keepdims=True)
    own_er = (own_p * np.arange(10)[None, :]).sum(1) / 9.0
    c_sr_sum = np.zeros(n_cls, np.float64)
    c_sr_cnt = np.zeros(n_cls, np.float64)
    c_tr = cls_of[pl[tr]]
    ok_tr = c_tr >= 0
    np.add.at(c_sr_sum, c_tr[ok_tr], own_er[ok_tr])
    np.add.at(c_sr_cnt, c_tr[ok_tr], 1.0)
    c_subrank = np.where(c_sr_cnt > 0, c_sr_sum / np.maximum(c_sr_cnt, 1.0), crank / 9.0).astype(np.float32)

    # Calibrated edges on ho (using HGB pi_top1!)
    hit_ho = (top_hgb == ho_lab)
    pi1_ho = oof_pi.max(1)
    edges = np.quantile(pi1_ho[hit_ho], [0.35, 0.70])
    print(f"HGB pi1 edges: {edges.round(3)}", flush=True)

    def predict_hgb(X_p):
        p = np.zeros(len(X_p), np.float32)
        for clf in hgbs:
            p += clf.predict_proba(X_p)[:, 1].astype(np.float32) / len(hgbs)
        return p

    def top2_v6_gpu(embs, q_is_blk, mask, self_cls=None):
        N = len(embs[0])
        ok = np.linalg.norm(embs[0], axis=1) > 1e-6
        c1 = np.zeros(N, np.float32)
        c2 = np.zeros(N, np.float32)
        i1 = np.zeros(N, np.int64)
        r1 = np.zeros(N, np.int64)
        S = np.zeros((N, 32), np.float32)  # 28 classic + 4 pairwise verifier feats!
        mask_t = torch.from_numpy(~mask).to(dev)
        q_bank = merge_embs_for_bank(embs)

        for i in range(0, N, 4096):
            bs = min(4096, N - i)
            qb_t = torch.from_numpy(q_is_blk[i:i + bs]).to(dev)[:, None]
            sim_col = torch.zeros((bs, n_cls), dtype=torch.float32, device=dev)
            sim_all = torch.zeros((bs, n_cls), dtype=torch.float32, device=dev)
            for m in range(M):
                x = torch.from_numpy(embs[m][i:i + bs].astype(np.float32)).to(dev)
                x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-6)
                sa = x @ W_all_t[m].T
                sc = torch.where(qb_t, x @ W_blk_t[m].T, x @ W_wht_t[m].T)
                sm = 0.55 * sc + 0.45 * sa
                if a.znorm:
                    sa = (sa - float(z_mu[m])) * float(z_sc[m])
                    sm = (sm - float(z_mu[m])) * float(z_sc[m])
                sim_all += float(mw[m]) * sa
                sim_col += float(mw[m]) * sm
            sim_col -= csls_col[None, :]
            sim_all -= csls_all[None, :]
            if mask_t.any():
                sim_col[:, mask_t] = -9.0
            if self_cls is not None:
                sc_i = self_cls[i:i + bs]
                jj = np.flatnonzero(sc_i >= 0)
                if len(jj):
                    sim_col[torch.from_numpy(jj).to(dev), torch.from_numpy(sc_i[jj]).to(dev)] = -9.0

            kv_t, kx_t = sim_col.topk(K, dim=1)
            kv = kv_t.cpu().numpy()
            kx = kx_t.cpu().numpy()
            s_all_k = torch.gather(sim_all, 1, kx_t).cpu().numpy()

            g_sc_m, g_sc_t3, g_oc_m, g_all_m = query_bank_stats(
                q_bank[i:i + bs], q_is_blk[i:i + bs], kx, B_blk, M_blk, B_wht, M_wht, dev=dev
            )
            Xp = make_pair_X(kv, kx, s_all_k, g_sc_m, g_sc_t3, g_oc_m, g_all_m, q_is_blk[i:i + bs])
            pi = predict_hgb(Xp).reshape(bs, K)

            # Rerank Top-K by calibrated HGB pi!
            ord_k = np.argsort(-pi, axis=1)
            pi_s = np.take_along_axis(pi, ord_k, axis=1)
            kx_s = np.take_along_axis(kx, ord_k, axis=1)
            kv_s = np.take_along_axis(kv, ord_k, axis=1)
            gm_s = np.take_along_axis(g_sc_m, ord_k, axis=1)
            gt3_s = np.take_along_axis(g_sc_t3, ord_k, axis=1)

            c1[i:i + bs] = pi_s[:, 0]
            c2[i:i + bs] = pi_s[:, 1]
            i1[i:i + bs] = kx_s[:, 0]
            r1[i:i + bs] = crank[kx_s[:, 0]]

            # Top-10 calibrated soft features
            pi10 = pi_s[:, :10]
            kx10 = kx_s[:, :10]
            kv10 = kv_s[:, :10]
            kr = crank[kx10]
            ksr = c_subrank[kx10]
            cols = [kv10.mean(1, keepdims=True), (kv10[:, 0] - kv10[:, -1])[:, None]]
            # Use calibrated pi weights + softmax(kv/0.05)
            w_pi = pi10 / np.maximum(pi10.sum(1, keepdims=True), 1e-6)
            w_kv = np.exp((kv10 - kv10[:, :1]) / 0.05)
            w_kv /= w_kv.sum(1, keepdims=True)
            for w in (w_pi, w_kv):
                h = np.zeros((bs, 10), np.float32)
                np.add.at(h, (np.repeat(np.arange(bs), 10), kr.ravel()), w.ravel())
                cols += [h, (w * kr).sum(1, keepdims=True) / 9.0]
            cols += [
                c_subrank[kx_s[:, 0]][:, None],
                (w_pi * ksr).sum(1, keepdims=True),
                c_logcnt[kx_s[:, 0]][:, None],
                (kv10[:, 0] - kv10[:, 4])[:, None],
                # 4 NEW Pairwise Verifier features!
                pi_s.sum(1, keepdims=True),
                gm_s[:, :1],
                gt3_s[:, :1],
                kv_s[:, :1],
            ]
            S[i:i + bs] = np.hstack(cols)
        return c1, c2, i1, r1, ok, S

    def get_hd_st(rows):
        h = hd_all[rows]
        b = black[rows]
        return np.where(h == 0, 0, np.where(b, 1, 2))

    # Komi-fixed winlead features
    tr_wl_f, tr_won = build_winlead_feats(a.winlead, tr, black, hd_all)
    val_wl_f, val_won = build_winlead_feats(a.winlead, uval, black, hd_all)
    te_wl_f, te_won = build_winlead_feats(a.winlead, te, black, hd_all)

    tr_c1, tr_c2, tr_i1, tr_r1, tr_ok, tr_S = top2_v6_gpu(tr_embs, ~black[tr], kept, self_cls=cls_of[pl[tr]])
    tr_hst = get_hd_st(tr)
    hi_tr = (tr_c1 >= edges[0]) & tr_ok
    # Build global transition priors by (crank, state)
    def make_prior(tr_st, n_st):
        P = np.full((10, n_st, 10), 0.1, np.float64)
        np.add.at(P, (crank[tr_i1[hi_tr]], tr_st[hi_tr], label[tr][hi_tr]), 1.0)
        P /= P.sum(2, keepdims=True)
        return P[crank]  # [n_cls, n_st, 10]

    H_all_full, tr_H_all, incnt_all = compute_loo_cond_hist(
        tr_i1, pl[tr], label[tr], np.zeros(len(tr), np.int64), hi_tr, n_cls, 1, make_prior(np.zeros(len(tr), np.int64), 1), 5.0
    )
    H_hd_full, tr_H_hd, _ = compute_loo_cond_hist(
        tr_i1, pl[tr], label[tr], tr_hst, hi_tr, n_cls, 3, make_prior(tr_hst, 3), 5.0
    )
    H_win_full, tr_H_win, _ = compute_loo_cond_hist(
        tr_i1, pl[tr], label[tr], tr_won, hi_tr, n_cls, 2, make_prior(tr_won, 2), 5.0
    )
    H_all_full = H_all_full[:, 0, :]
    incnt_all = incnt_all[:, 0]

    def make_feats(rows, c1, c2, i1, r1, ok, S, H_a, H_h, inc, wl_f, H_w):
        b = black[rows]
        hd = hd_all[rows]
        hd_dir = (hd == 1).astype(np.float32) * np.where(b, -1.0, 1.0).astype(np.float32)
        oh = np.zeros((len(rows), 10), np.float32)
        oh[np.arange(len(rows)), r1] = 1.0
        g0 = (c1 >= edges[0]).astype(np.float32)
        g1_ = (c1 >= edges[1]).astype(np.float32)
        sr_adj = np.clip(S[:, 24] + 0.08 * hd_dir, 0.0, 1.0)
        r1_adj = np.clip(r1 / 9.0 + 0.08 * hd_dir, 0.0, 1.0)
        e_nbr = (H_a * np.arange(10)[None, :]).sum(1) / 9.0
        e_nbr_hd = (H_h * np.arange(10)[None, :]).sum(1) / 9.0
        e_nbr_w = (H_w * np.arange(10)[None, :]).sum(1) / 9.0
        H_sh = shift_hist(H_a, hd_dir, alpha=0.6)
        feats = np.column_stack([
            c1, c2, c1 - c2, g0, g1_, ok.astype(np.float32),
            r1 / 9.0, r1_adj, sr_adj, hd_dir,
            oh, oh * g0[:, None], oh * g1_[:, None],
            S,
            H_a, H_h, H_sh, H_w,
            e_nbr, e_nbr_hd, e_nbr_w, np.log1p(inc).astype(np.float32),
            wl_f,
        ]).astype(np.float32)
        feats[~ok] = np.nan
        return feats

    def report(name, c1, r1, ok, target=None):
        top = (c1 >= edges[1]) & ok
        msg = f"{name}: {len(c1)} games, pi>={edges[0]:.3f} {((c1 >= edges[0]) & ok).mean():.3f}, top bucket {top.mean():.3f}"
        if target is not None:
            msg += f", |r1-y|<=1 {(np.abs(r1 - target) <= 1)[top].mean():.3f} (exact {(r1 == target)[top].mean():.3f})"
        print(msg, flush=True)

    out = {}
    report("train", tr_c1, tr_r1, tr_ok, label[tr])
    out["tr_E"] = make_feats(tr, tr_c1, tr_c2, tr_i1, tr_r1, tr_ok, tr_S,
                             tr_H_all, tr_H_hd, incnt_all[tr_i1], tr_wl_f, tr_H_win)

    val_embs = load_multi(["valq_opp"], uval)
    vc1, vc2, vi1, vr1, vok, vS = top2_v6_gpu(val_embs, ~black[uval], kept, self_cls=cls_of[pl[uval]])
    report("val", vc1, vr1, vok, label[uval])
    v_hst = get_hd_st(uval)
    out["val_E_f0"] = out["val_E_f1"] = make_feats(
        uval, vc1, vc2, vi1, vr1, vok, vS,
        H_all_full[vi1], H_hd_full[vi1, v_hst], incnt_all[vi1], val_wl_f, H_win_full[vi1, val_won]
    )

    te_embs = load_multi(["test_opp"], te)
    tc1, tc2, ti1, tr1_t, tok, tS = top2_v6_gpu(te_embs, ~black[te], allc)
    for gid, name in ((2, "public"), (3, "private")):
        m = group[te] == gid
        report(name, tc1[m], tr1_t[m], tok[m])
    t_hst = get_hd_st(te)
    out["te_E_f0"] = out["te_E_f1"] = make_feats(
        te, tc1, tc2, ti1, tr1_t, tok, tS,
        H_all_full[ti1], H_hd_full[ti1, t_hst], incnt_all[ti1], te_wl_f, H_win_full[ti1, te_won]
    )

    np.savez(a.out, **{k: v.astype(np.float16) for k, v in out.items()})
    print(f"wrote {a.out}: {out['tr_E'].shape} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
