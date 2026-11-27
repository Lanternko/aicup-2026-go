"""E-161 / E-162: Upgraded multi-model cosine-averaged opponent-ID features (oppfeat_ens_v2.py):
  1. Gallery-Side CSLS hubness normalization (--csls_alpha 0.30, or 0.0 for raw cos).
  2. Strictly leave-one-player-out (LOO) Per-Player Incoming Empirical Bayes Neighbor Rank Histograms
     from the 769,280 group==0 training games:
       - H_all[c, 10]: overall incoming rank histogram of players who played opponent c
       - H_hd[c, h, 10]: handicap-conditioned incoming rank histogram (h in {own_weak(-1), even(0), own_strong(+1)})
       - H_win[c, w, 10]: (when --winlead is provided!) win/loss-conditioned incoming rank histogram
         (rank distribution of players who BEAT c vs LOST TO c!)
  3. Explicit handicap-direction shifted rank features: hd_dir = hd * (1 - 2 * own_black),
     shifted r1, shifted continuous subrank, shifted e_nbr, and shifted H_all.
  4. Within-question rematch denoising (--rematch_th 0.48) averaging opp embeddings of rematch pairs
     inside the same question before gallery lookup.
  5. Optional --winlead setkfl/winlead_k8.npz appends 26 own-POV conditional winrate / scoreLead /
     trajectory / game-complexity features + H_win[c, w] + e_nbr_win!

All 60 original oppfeat_ens.py columns are preserved intact!
"""
from __future__ import annotations

import argparse
import time
import numpy as np
import torch


def build_winlead_feats(wl_path: str, rows: np.ndarray, black: np.ndarray, hd: np.ndarray):
    """Convert raw Black-POV winlead_k8.npz into 26 own-POV features + binary own_won flag."""
    z = np.load(wl_path)
    wr_b = z["wr_b"][rows].astype(np.float32)       # [N, 8]
    lead_b = z["lead_b"][rows].astype(np.float32)   # [N, 8]
    stdev = z["stdev"][rows].astype(np.float32)     # [N, 8]
    sharp = z["own_sharp"][rows].astype(np.float32) # [N, 8]
    nt = z["n_turns"][rows].astype(np.float32)      # [N]

    ob = black[rows].astype(bool)
    is_hd1 = (hd[rows] == 1)
    # Carbon Top-1 Fix: kgft.py hardcoded komi=6.5 even for HD=1 (true komi=0.5), shifting HD=1 lead_b by -6.5 pts!
    if is_hd1.any():
        lead_b = lead_b.copy()
        wr_b = wr_b.copy()
        lead_b[is_hd1] += 6.5
        # Shift winrate logit consistently with +6.5 pts komi correction (calibrated to KataGo stdev)
        sd_eff = np.clip(np.nan_to_num(stdev[is_hd1], nan=12.0), 4.0, 30.0)
        p_clip = np.clip(wr_b[is_hd1], 1e-4, 1.0 - 1e-4)
        logit = np.log(p_clip / (1.0 - p_clip)) + (6.5 / sd_eff) * 1.6
        wr_b[is_hd1] = 1.0 / (1.0 + np.exp(-np.clip(logit, -12.0, 12.0)))

    sgn = np.where(ob, 1.0, -1.0).astype(np.float32)[:, None]
    wr = np.where(ob[:, None], wr_b, 1.0 - wr_b)           # own winrate [N, 8]
    lead = sgn * lead_b                                     # own scoreLead [N, 8]
    lead_t = np.tanh(lead / 20.0)                           # bounded [-1, 1] [N, 8]

    fin_wr = wr[:, -1]
    fin_lead_t = lead_t[:, -1]
    fin_win = (fin_wr > 0.5).astype(np.float32)
    last_mover_blk = ((nt.astype(np.int32) - 1) % 2 == 0)
    own_last_move = (last_mover_blk == ob).astype(np.float32)

    max_lead = lead_t.max(1)
    min_lead = lead_t.min(1)
    swing = max_lead - min_lead
    comeback = fin_lead_t - min_lead
    throw = max_lead - fin_lead_t
    last_drop = lead_t[:, -1] - lead_t[:, -2]
    mean_sd = np.nanmean(stdev, axis=1) / 30.0
    fin_sd = stdev[:, -1] / 30.0
    mean_sharp = np.nanmean(sharp, axis=1)
    fin_sharp = sharp[:, -1]
    hd_dir = (hd[rows].astype(np.float32) == 1.0).astype(np.float32) * sgn[:, 0] * (-1.0)

    feats = np.column_stack([
        wr,                                                 # 8: wr at 20%,35%,50%,65%,80%,90%,n-1,n
        lead_t[:, [0, 2, 5, 7]],                            # 4: tanh(lead/20) at 20%,50%,90%,final
        fin_win, own_last_move,                             # 2
        max_lead, min_lead, swing, comeback, throw, last_drop,  # 6
        mean_sd, fin_sd, mean_sharp, fin_sharp,             # 4
        hd_dir, fin_lead_t * (1.0 + 0.5 * np.abs(hd_dir)),  # 2
    ])
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    own_won = (fin_wr > 0.5).astype(np.int64)
    return feats, own_won


def shift_hist(H: np.ndarray, shift_dir: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """Shift a 10-rank histogram up by alpha when shift_dir>0, down when shift_dir<0."""
    out = H.copy()
    up = shift_dir > 0.5
    dn = shift_dir < -0.5
    if up.any():
        h = H[up]
        shifted = np.zeros_like(h)
        shifted[:, 1:] = h[:, :-1]
        shifted[:, -1] += h[:, -1]
        out[up] = (1.0 - alpha) * h + alpha * shifted
    if dn.any():
        h = H[dn]
        shifted = np.zeros_like(h)
        shifted[:, :-1] = h[:, 1:]
        shifted[:, 0] += h[:, 0]
        out[dn] = (1.0 - alpha) * h + alpha * shifted
    return out


def compute_loo_cond_hist(tr_i1, tr_pl, tr_y, tr_st, hi_tr, n_cls, n_st, prior_cs, m_prior):
    """Build strictly leave-one-player-out conditional incoming rank histograms.
    Returns:
      H_full [n_cls, n_st, 10] (for val/test, 100% leak-free because only group==0 train is used)
      tr_H   [len(tr_i1), 10]  (for train rows, with query player's own contribution subtracted!)
    """
    C = np.zeros((n_cls, n_st, 10), np.float64)
    np.add.at(C, (tr_i1[hi_tr], tr_st[hi_tr], tr_y[hi_tr]), 1.0)
    H_full = ((C + m_prior * prior_cs) / (C.sum(2, keepdims=True) + m_prior)).astype(np.float32)

    # Exact LOO for training rows
    tr_H = H_full[tr_i1, tr_st].copy()
    hi_idx = np.flatnonzero(hi_tr)
    # Key = (tr_pl * n_cls + tr_i1) * n_st + tr_st
    stride = n_cls * n_st
    keys_hi = tr_pl[hi_idx].astype(np.int64) * stride + tr_i1[hi_idx].astype(np.int64) * n_st + tr_st[hi_idx].astype(np.int64)
    uk, cnt_pk = np.unique(keys_hi, return_counts=True)
    all_keys = tr_pl.astype(np.int64) * stride + tr_i1.astype(np.int64) * n_st + tr_st.astype(np.int64)
    pos_k = np.searchsorted(uk, all_keys)
    found = (pos_k < len(uk)) & (uk[np.minimum(pos_k, len(uk) - 1)] == all_keys)
    adj_rows = np.flatnonzero(found)
    if len(adj_rows):
        c_adj = tr_i1[adj_rows]
        s_adj = tr_st[adj_rows]
        r_adj = tr_y[adj_rows]
        sub_n = cnt_pk[pos_k[adj_rows]].astype(np.float64)
        C_sub = C[c_adj, s_adj].copy()
        C_sub[np.arange(len(adj_rows)), r_adj] = np.maximum(0.0, C_sub[np.arange(len(adj_rows)), r_adj] - sub_n)
        tr_H[adj_rows] = ((C_sub + m_prior * prior_cs[c_adj, s_adj]) / (C_sub.sum(1, keepdims=True) + m_prior)).astype(np.float32)
    return H_full, tr_H, C.sum(2).astype(np.float32)


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma list of SeqAgg run dirs with same gallery")
    ap.add_argument("--seq", default="task2_seq.npz")
    ap.add_argument("--players", default="task2_player.npy")
    ap.add_argument("--set", default="setkfl/set_pfkfla.npz")
    ap.add_argument("--winlead", default="", help="optional setkfl/winlead_k8.npz to append 26 win/lead + H_win features")
    ap.add_argument("--extra", default="", help="optional extra per-game npz (e.g. setkfl/seqrank20.npz) to append")
    ap.add_argument("--keep", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rematch_th", type=float, default=0.48, help="cosine threshold for within-question rematch denoising (0=off)")
    ap.add_argument("--csls_alpha", type=float, default=0.30, help="CSLS gallery hubness weight (0=raw cos, <0=auto)")
    ap.add_argument("--znorm", action="store_true", help="per-model Z-normalize cosine similarities before weighted sum")
    ap.add_argument("--weights", default="", help="comma-separated per-model weights (default: uniform)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    runs = [r.strip() for r in a.runs.split(",") if r.strip()]
    s = np.load(a.seq)
    label, group, hd_all, black = s["label"], s["group"], s["hd"].astype(np.int64), s["black"].astype(bool)
    pl = np.load(a.players)

    czs = [np.load(f"{r}/classes.npz") for r in runs]
    cls = czs[0]["cls_players"]
    for c in czs[1:]:
        assert np.array_equal(c["cls_players"], cls), "gallery mismatch across --runs"
    Ws = []
    for c in czs:
        W = c["W"].astype(np.float32)
        W /= np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-6)
        Ws.append(W)
    Ws_t = [torch.from_numpy(W).to(dev) for W in Ws]
    n_cls = len(cls)

    first = np.full(pl.max() + 1, -1)
    first[pl[pl >= 0][::-1]] = np.flatnonzero(pl >= 0)[::-1]
    crank = label[first[cls]].astype(np.int64)
    cls_of = np.full(pl.max() + 2, -1, np.int64)
    cls_of[cls] = np.arange(n_cls)
    kept = np.ones(n_cls, bool) if a.keep >= 1 else np.random.default_rng(1000 + a.seed).random(n_cls) < a.keep
    allc = np.ones(n_cls, bool)

    gal_cnt = np.bincount(pl[pl >= 0], minlength=pl.max() + 1)[cls].astype(np.float32)
    c_logcnt = np.log1p(gal_cnt) / 6.0

    zs = np.load(a.set)
    tr, te = zs["tr_rows"], zs["te_rows"]
    uval = np.unique(s["val_rows"])
    c_subrank = crank.astype(np.float32) / 9.0
    if "tr_X" in zs.files and zs["tr_X"].shape[1] >= 13:
        tr_lp = np.nan_to_num(zs["tr_X"][:, 3:13].astype(np.float32), nan=-10.0)
        tr_lp -= tr_lp.max(1, keepdims=True)
        tr_p = np.exp(tr_lp)
        tr_p /= np.maximum(tr_p.sum(1, keepdims=True), 1e-8)
        tr_er = (tr_p * np.arange(10, dtype=np.float32)[None]).sum(1)
        tr_cls = cls_of[pl[tr]]
        ok_c = tr_cls >= 0
        sr_sum = np.zeros(n_cls, np.float64)
        sr_cnt = np.zeros(n_cls, np.float64)
        np.add.at(sr_sum, tr_cls[ok_c], tr_er[ok_c])
        np.add.at(sr_cnt, tr_cls[ok_c], 1.0)
        has = sr_cnt > 0
        c_subrank[has] = (sr_sum[has] / sr_cnt[has] / 9.0).astype(np.float32)

    def load_multi(names, rows_wanted):
        embs = []
        for rdir in runs:
            zlist = [np.load(f"{rdir}/pred_{n}.npz") for n in names]
            rows = np.concatenate([z["rows"] for z in zlist])
            emb = np.concatenate([z["emb"] for z in zlist])
            o = np.argsort(rows)
            i = o[np.searchsorted(rows[o], rows_wanted)]
            assert np.array_equal(rows[i], rows_wanted)
            embs.append(emb[i])
        return embs

    # 1. Per-model Z-norm stats (optional --znorm) + Gallery-side CSLS neighborhood mean r_c [n_cls]
    tr_embs = load_multi([f"trall_opp_{j}" for j in range(8)], tr)
    bg_idx = np.random.default_rng(42).choice(len(tr), 20000, replace=False)
    M = len(runs)
    if a.weights:
        mw = np.array([float(w) for w in a.weights.split(",")], dtype=np.float32)
        assert len(mw) == M, f"weights len {len(mw)} != {M}"
        mw = mw / mw.sum()
    else:
        mw = np.full(M, 1.0 / M, dtype=np.float32)
    z_mu = np.zeros(M, dtype=np.float32)
    z_sc = np.ones(M, dtype=np.float32)

    bg_sim = torch.zeros((20000, n_cls), dtype=torch.float32, device=dev)
    for m in range(M):
        x = torch.from_numpy(tr_embs[m][bg_idx].astype(np.float32)).to(dev)
        x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-6)
        sm = x @ Ws_t[m].T
        if a.znorm:
            mu = float(sm.mean().item())
            sd = float(sm.std().item())
            z_mu[m] = mu
            z_sc[m] = 0.06 / max(sd, 1e-6)
            sm = (sm - mu) * z_sc[m]
        bg_sim += float(mw[m]) * sm
    r_c = bg_sim.topk(20, dim=0).values.mean(0)
    del bg_sim
    torch.cuda.empty_cache()

    ho_embs = [np.load(f"{r}/pred_ho.npz")["emb"] for r in runs]
    ho_lab = czs[0]["ho_lab"]
    sim_ho = torch.zeros((len(ho_embs[0]), n_cls), dtype=torch.float32, device=dev)
    for m in range(M):
        x = torch.from_numpy(ho_embs[m].astype(np.float32)).to(dev)
        x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-6)
        sm = x @ Ws_t[m].T
        if a.znorm:
            sm = (sm - float(z_mu[m])) * float(z_sc[m])
        sim_ho += float(mw[m]) * sm

    if a.csls_alpha >= 0:
        best_alpha = float(a.csls_alpha)
        s_a = sim_ho - best_alpha * r_c[None, :]
        best_ho = float((s_a.argmax(1).cpu().numpy() == ho_lab).mean())
        print(f"Using fixed CSLS alpha={best_alpha:.2f} (ho_top1={best_ho:.4f})", flush=True)
    else:
        best_alpha, best_ho = 0.0, -1.0
        for alpha in (0.0, 0.2, 0.30, 0.40, 0.50):
            s_a = sim_ho - alpha * r_c[None, :]
            acc = float((s_a.argmax(1).cpu().numpy() == ho_lab).mean())
            if acc > best_ho:
                best_ho, best_alpha = acc, alpha
        print(f"Chosen CSLS alpha={best_alpha:.2f} (ho_top1={best_ho:.4f})", flush=True)
    csls_bias = (best_alpha * r_c).to(dev)

    s_ho_best = (sim_ho - csls_bias[None, :]).cpu().numpy()
    hit_ho = s_ho_best.argmax(1) == ho_lab
    h1_ho = s_ho_best.max(1)
    edges = np.quantile(h1_ho[hit_ho], [0.35, 0.70])
    print(f"ens({M} models) classes {n_cls}, kept {kept.sum()}; edges {edges.round(3)}", flush=True)
    del sim_ho, s_ho_best

    def top2_ens_gpu(embs, mask, self_cls=None):
        N = len(embs[0])
        ok = np.linalg.norm(embs[0], axis=1) > 1e-6
        c1 = np.zeros(N, np.float32)
        c2 = np.zeros(N, np.float32)
        i1 = np.zeros(N, np.int64)
        r1 = np.zeros(N, np.int64)
        S = np.zeros((N, 28), np.float32)
        mask_t = torch.from_numpy(~mask).to(dev)
        for i in range(0, N, 8192):
            bs = min(8192, N - i)
            sim = torch.zeros((bs, n_cls), dtype=torch.float32, device=dev)
            for m in range(M):
                x = torch.from_numpy(embs[m][i:i + bs].astype(np.float32)).to(dev)
                x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-6)
                sm = x @ Ws_t[m].T
                if a.znorm:
                    sm = (sm - float(z_mu[m])) * float(z_sc[m])
                sim += float(mw[m]) * sm
            sim -= csls_bias[None, :]
            if mask_t.any():
                sim[:, mask_t] = -9.0
            if self_cls is not None:
                sc = self_cls[i:i + bs]
                j = np.flatnonzero(sc >= 0)
                if len(j):
                    sim[torch.from_numpy(j).to(dev), torch.from_numpy(sc[j]).to(dev)] = -9.0
            kv_t, kx_t = sim.topk(10, dim=1)
            kv = kv_t.cpu().numpy()
            kx = kx_t.cpu().numpy()
            c1[i:i + bs] = kv[:, 0]
            c2[i:i + bs] = kv[:, 1]
            i1[i:i + bs] = kx[:, 0]
            r1[i:i + bs] = crank[kx[:, 0]]
            kr = crank[kx]
            ksr = c_subrank[kx]
            cols = [kv.mean(1, keepdims=True), (kv[:, 0] - kv[:, -1])[:, None]]
            w02 = None
            for tau in (0.02, 0.05):
                w = np.exp((kv - kv[:, :1]) / tau)
                w /= w.sum(1, keepdims=True)
                if tau == 0.02:
                    w02 = w
                h = np.zeros((bs, 10), np.float32)
                np.add.at(h, (np.repeat(np.arange(bs), 10), kr.ravel()), w.ravel())
                cols += [h, (w * kr).sum(1, keepdims=True) / 9.0]
            cols += [
                c_subrank[kx[:, 0]][:, None],
                (w02 * ksr).sum(1, keepdims=True),
                c_logcnt[kx[:, 0]][:, None],
                (kv[:, 0] - kv[:, 4])[:, None],
            ]
            S[i:i + bs] = np.hstack(cols)
        return c1, c2, i1, r1, ok, S

    def get_hd_st(rows):
        # 0 = own weaker (hd=1 & own_blk), 1 = even (hd=0), 2 = own stronger (hd=1 & ~own_blk)
        ob = black[rows]
        h1 = (hd_all[rows] == 1)
        return np.where(h1, np.where(ob, 0, 2), 1).astype(np.int64)

    # 2. First pass on train -> strictly LOO H_all, H_hd, and (if --winlead) H_win!
    tr_c1, tr_c2, tr_i1, tr_r1, tr_ok, tr_S = top2_ens_gpu(tr_embs, kept, cls_of[pl[tr]])
    hi_tr = (tr_c1 >= edges[0]) & tr_ok
    tr_pl = pl[tr]
    tr_y = label[tr].astype(np.int64)

    # Global transition prior M_glob[opp_rank, target_rank]
    M_glob = np.full((10, 10), 1.0, np.float64)
    np.add.at(M_glob, (tr_r1[hi_tr], tr_y[hi_tr]), 1.0)
    M_glob /= M_glob.sum(1, keepdims=True)

    # (a) Overall H_all [n_cls, 1, 10]
    prior_all = M_glob[crank][:, None, :]
    H_all_full, tr_H_all, incnt_all = compute_loo_cond_hist(
        tr_i1, tr_pl, tr_y, np.zeros(len(tr), np.int64), hi_tr, n_cls, 1, prior_all, m_prior=5.0
    )
    H_all_full = H_all_full[:, 0, :]  # [n_cls, 10]
    incnt_all = incnt_all[:, 0]

    # (b) Handicap-conditioned H_hd [n_cls, 3, 10] shrinking toward shifted H_all!
    tr_hst = get_hd_st(tr)
    prior_hd = np.stack([
        shift_hist(H_all_full, np.full(n_cls, -1.0, np.float32), alpha=0.55),
        H_all_full,
        shift_hist(H_all_full, np.full(n_cls, +1.0, np.float32), alpha=0.55),
    ], axis=1)  # [n_cls, 3, 10]
    H_hd_full, tr_H_hd, _ = compute_loo_cond_hist(
        tr_i1, tr_pl, tr_y, tr_hst, hi_tr, n_cls, 3, prior_hd, m_prior=5.0
    )

    # (c) Win/loss-conditioned H_win [n_cls, 2, 10] if --winlead is provided!
    tr_wl_f, val_wl_f, te_wl_f = None, None, None
    H_win_full, tr_H_win = None, None
    if a.winlead:
        tr_wl_f, tr_won = build_winlead_feats(a.winlead, tr, black, hd_all)
        val_wl_f, val_won = build_winlead_feats(a.winlead, uval, black, hd_all)
        te_wl_f, te_won = build_winlead_feats(a.winlead, te, black, hd_all)
        prior_win = np.stack([
            shift_hist(H_all_full, np.full(n_cls, -1.0, np.float32), alpha=0.35),  # lost to c -> slightly weaker
            shift_hist(H_all_full, np.full(n_cls, +1.0, np.float32), alpha=0.35),  # beat c -> slightly stronger
        ], axis=1)  # [n_cls, 2, 10]
        H_win_full, tr_H_win, _ = compute_loo_cond_hist(
            tr_i1, tr_pl, tr_y, tr_won, hi_tr, n_cls, 2, prior_win, m_prior=6.0
        )

    def make_feats(rows, c1, c2, i1, r1, ok, S, H_all_row, H_hd_row, incnt_row, wl_f=None, H_win_row=None):
        oh = np.eye(10, dtype=np.float32)[r1]
        gate0 = (c1 >= edges[0]).astype(np.float32)[:, None]
        gate1 = (c1 >= edges[1]).astype(np.float32)[:, None]
        ob = black[rows]
        h1 = (hd_all[rows] == 1)
        hd_dir = np.where(h1, np.where(ob, -1.0, +1.0), 0.0).astype(np.float32)
        H_shift = shift_hist(H_all_row, hd_dir, alpha=0.6)
        ks = np.arange(10, dtype=np.float32)[None, :]
        e_nbr = (H_all_row * ks).sum(1)
        e_nbr_hd = (H_hd_row * ks).sum(1)
        r1_adj = np.clip(r1.astype(np.float32) + 0.6 * hd_dir, 0.0, 9.0) / 9.0
        sr_adj = np.clip(c_subrank[i1] * 9.0 + 0.6 * hd_dir, 0.0, 9.0) / 9.0
        log_in = np.log1p(incnt_row) / 5.0

        parts = [
            c1[:, None], (c1 - c2)[:, None], oh, oh * gate0, oh * gate1, S,  # 60 original
            H_shift * gate0,                     # 10: handicap-shifted EB H_all
            H_hd_row * gate0,                    # 10: exact LOO handicap-conditioned H_hd!
            (e_nbr / 9.0)[:, None] * gate0,      # 1
            (e_nbr_hd / 9.0)[:, None] * gate0,   # 1
            r1_adj[:, None] * gate0,             # 1
            sr_adj[:, None] * gate0,             # 1
            log_in[:, None] * gate0,             # 1
            hd_dir[:, None],                     # 1  (total 86 cols without winlead)
        ]
        X_oid = np.hstack(parts)
        X_oid[~ok] = 0.0

        if wl_f is not None and H_win_row is not None:
            e_nbr_win = (H_win_row * ks).sum(1)
            W_part = np.hstack([
                H_win_row * gate0,                  # 10: exact LOO win/loss-conditioned H_win!
                (e_nbr_win / 9.0)[:, None] * gate0, # 1
            ])
            W_part[~ok] = 0.0
            # Note: wl_f (26 cols) is ALWAYS valid even when opponent is unmatched (~ok)!
            X_oid = np.hstack([X_oid, W_part, wl_f])
        return X_oid.astype(np.float16)

    def rematch_denoise(embs, q_groups, th):
        if th <= 0:
            return embs
        out = [e.astype(np.float32).copy() for e in embs]
        normed = [e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6) for e in out]
        n_pairs = 0
        for g in q_groups:
            if len(g) < 2:
                continue
            sim = np.zeros((len(g), len(g)), np.float32)
            for m in range(M):
                x = normed[m][g]
                sim += x @ x.T
            sim /= M
            np.fill_diagonal(sim, 0.0)
            adj = sim >= th
            if not adj.any():
                continue
            n_pairs += int(adj.sum()) // 2
            for m in range(M):
                x = normed[m][g]
                blended = x + 0.7 * (adj.astype(np.float32) @ x)
                blended /= np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-6)
                out[m][g] = blended
        print(f"  rematch_denoise (th={th:.2f}): merged {n_pairs} pairs across {len(q_groups)} questions", flush=True)
        return [e.astype(np.float16) for e in out]

    def report(name, c1, r1, ok, target=None):
        top = (c1 >= edges[1]) & ok
        msg = f"{name}: {len(c1)} games, cos>={edges[0]:.3f} {((c1 >= edges[0]) & ok).mean():.3f}, top bucket {top.mean():.3f}"
        if target is not None:
            msg += f", |matched - target| <= 1 there {(np.abs(r1 - target) <= 1)[top].mean():.3f} (exact {(r1 == target)[top].mean():.3f})"
        print(msg, flush=True)

    out = {}
    report("train", tr_c1, tr_r1, tr_ok, label[tr])
    out["tr_E"] = make_feats(tr, tr_c1, tr_c2, tr_i1, tr_r1, tr_ok, tr_S,
                             tr_H_all, tr_H_hd, incnt_all[tr_i1], tr_wl_f, tr_H_win)

    val_embs = load_multi(["valq_opp"], uval)
    if a.rematch_th > 0:
        pos_u = np.searchsorted(uval, s["val_rows"])
        vo = s["val_owner"]
        vgroups = [np.unique(pos_u[vo == q]) for q in range(int(vo.max()) + 1)]
        val_embs = rematch_denoise(val_embs, vgroups, a.rematch_th)
    vc1, vc2, vi1, vr1, vok, vS = top2_ens_gpu(val_embs, kept, self_cls=cls_of[pl[uval]])
    report("val", vc1, vr1, vok, label[uval])
    v_hst = get_hd_st(uval)
    v_H_win = H_win_full[vi1, val_won] if H_win_full is not None else None
    out["val_E_f0"] = out["val_E_f1"] = make_feats(uval, vc1, vc2, vi1, vr1, vok, vS,
                                                   H_all_full[vi1], H_hd_full[vi1, v_hst], incnt_all[vi1], val_wl_f, v_H_win)

    te_embs = load_multi(["test_opp"], te)
    if a.rematch_th > 0:
        te_ow = s["test_owner"][te]
        te_g = group[te]
        tgroups = []
        for gid in (2, 3):
            idx = np.flatnonzero(te_g == gid)
            for q in range(int(te_ow[idx].max()) + 1):
                tgroups.append(idx[te_ow[idx] == q])
        te_embs = rematch_denoise(te_embs, tgroups, a.rematch_th)
    tc1, tc2, ti1, tr1_t, tok, tS = top2_ens_gpu(te_embs, allc)
    for gid, name in ((2, "public"), (3, "private")):
        m = group[te] == gid
        report(name, tc1[m], tr1_t[m], tok[m])
    t_hst = get_hd_st(te)
    t_H_win = H_win_full[ti1, te_won] if H_win_full is not None else None
    out["te_E_f0"] = out["te_E_f1"] = make_feats(te, tc1, tc2, ti1, tr1_t, tok, tS,
                                                 H_all_full[ti1], H_hd_full[ti1, t_hst], incnt_all[ti1], te_wl_f, t_H_win)

    if a.extra:
        ex = np.load(a.extra)
        for k in ("tr_E", "val_E_f0", "val_E_f1", "te_E_f0", "te_E_f1"):
            out[k] = np.hstack([out[k], ex[k].astype(np.float16)])

    np.savez(a.out, keep=a.keep, edges=edges, csls_alpha=best_alpha, **out)
    print(f"wrote {a.out}: {out['tr_E'].shape} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
