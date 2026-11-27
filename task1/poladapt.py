"""KataGo humanv0 Personalized Policy Adapter & Policy-Centered Fisher Score (Track 1 probe).

    python poladapt.py --seq ../aicup-go-task1/task1v2_seq.npz --h1 H1_folds.npz \
        --diag ../aicup-go-t1eval/runs/diag --out runs/poladapt

Unlike kgid (which only looks at trunk[mv] and board-mean), this models each candidate c as a
personalized policy perturbation Delta_w_c in R^384 on top of frozen humanv0:
    logits_c(s, a) = l0(s, a) + Delta_w_c^T h(s, a)

For every own move (s_t, a_t), the exact first-order score (gradient at Delta_w = 0) is:
    g_t = h(s_t, a_t) - E_{a' ~ p0(.|s_t)}[h(s_t, a')]
which automatically zeroes out forced moves (p0 ~ 1) and isolates the player's stylistic choice
against the rejected alternatives!

Second-order Newton / Laplace LLR using exact diagonal Fisher H_diag and exact full 384x384 pooled
Fisher covariance F_bar:
    Delta_w_c = (n_c * F_bar + lam * I)^{-1} g_c
    LLR(q, c) = Delta_w_c^T g_q - 0.5 * n_q * Delta_w_c^T F_bar Delta_w_c

Zero Task-2 leakage (uses frozen open-source humanv0), zero transduction (per-candidate only).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    import kgft as KG
except ImportError:
    from task2 import kgft as KG

RANK_W = np.exp(-np.arange(5))


def dump_turns(moves, black, rows, K, seed=42):
    n_turns = (moves[rows] != KG.PAD).sum(1)
    rng = np.random.default_rng(seed)
    T = np.empty((len(rows), K), np.int32)
    nv = np.empty(len(rows), np.int16)
    for i, g in enumerate(rows):
        own = np.arange(0 if black[g] else 1, n_turns[i], 2)
        if len(own) >= K:
            T[i], nv[i] = np.sort(rng.choice(own, K, replace=False)), K
        else:
            nv[i] = len(own)
            if not len(own):
                own = np.array([max(int(n_turns[i]) - 1, 0)])
            T[i] = np.concatenate([own, np.full(K - len(own), own[-1])])
    return T, nv


def score(S, truth):
    top = np.argsort(-S, 1)[:, :5]
    return ((top == truth[:, None]) * RANK_W).sum(1)


def zs(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)


@torch.no_grad()
def extract(m, meta_r, moves, black, rows, K=64, bs=512, dev="cuda"):
    t0 = time.time()
    turns, nv = dump_turns(moves, black, rows, K, seed=42)
    board, mv, prev, ko, tn = KG.kg_build_keeps(moves[rows], turns)
    print(f"replayed {len(rows)} games x K={K} in {time.time() - t0:.1f}s", flush=True)

    N = len(rows)
    C = m.conv_spatial.out_channels  # 384
    g_all = np.zeros((N, C), np.float32)
    g_open = np.zeros((N, C), np.float32)
    h_raw = np.zeros((N, C), np.float32)
    h_diag = np.zeros((N, C), np.float32)
    n_open = np.zeros(N, np.int32)
    ll0 = np.zeros(N, np.float32)
    ent0 = np.zeros(N, np.float32)
    F_sum = torch.zeros((C, C), dtype=torch.float64, device=dev)
    n_pos_tot = 0

    # Flatten valid positions only
    valid = (np.arange(K)[None, :] < nv[:, None]) & (mv < 361)
    g_idx, k_idx = np.nonzero(valid)
    P = len(g_idx)
    print(f"scoring {P} valid positions (bs={bs})...", flush=True)
    t1 = time.time()

    m.eval()
    for i in range(0, P, bs):
        gi = g_idx[i:i + bs]
        ki = k_idx[i:i + bs]
        b_t = torch.from_numpy(board[gi, ki]).to(dev, non_blocking=True)
        pr_t = torch.from_numpy(prev[gi, ki]).to(dev, non_blocking=True)
        ko_t = torch.from_numpy(ko[gi, ki]).to(dev, non_blocking=True)
        tn_t = torch.from_numpy(tn[gi, ki]).to(dev, non_blocking=True)
        mv_t = torch.from_numpy(mv[gi, ki].astype(np.int64)).to(dev, non_blocking=True)

        sp, gl, meta = KG.kg_inputs(b_t, pr_t, ko_t, tn_t, meta_r)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mask = sp[:, 0:1]
            msh = mask.sum((2, 3), keepdim=True)
            ms = mask.sum()
            out = m.conv_spatial(sp) + m.linear_global(gl)[..., None, None] \
                + m.metadata_encoder(meta, None)[..., None, None]
            for blk in m.blocks:
                out = blk(out, mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)
            trunk = m.act_trunkfinal(m.norm_trunkfinal(out, mask=mask, mask_sum=ms))  # [B, C, 19, 19]
            pol = m.policy_head(trunk, mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)[:, 0, :361]

        H = trunk.flatten(2).float()  # [B, C, 361]
        logits = pol.float()
        # Mask occupied squares as illegal, except keep the actually played move legal
        occ = b_t > 0
        occ.scatter_(1, mv_t[:, None], False)
        logits = logits.masked_fill(occ, -1e9)
        logp = F.log_softmax(logits, dim=-1)
        p0 = logp.exp()  # [B, 361]

        mu_h = torch.einsum("bcn,bn->bc", H, p0)
        h_mv = H.gather(2, mv_t[:, None, None].expand(-1, C, 1))[..., 0]
        g_vec = h_mv - mu_h
        var_h = (torch.einsum("bcn,bn->bc", H * H, p0) - mu_h * mu_h).clamp(min=0.0)

        # Accumulate exact full 384x384 pooled Fisher covariance
        Hw = (H - mu_h[..., None]) * p0.sqrt()[:, None, :]  # [B, C, 361]
        Hw_flat = Hw.transpose(0, 1).reshape(C, -1)
        F_sum += (Hw_flat @ Hw_flat.T).double()
        n_pos_tot += len(gi)

        lp_mv = logp.gather(1, mv_t[:, None])[:, 0]
        ent = -(p0 * logp.clamp(min=-1e4)).sum(1)

        g_np = g_vec.cpu().numpy()
        hr_np = h_mv.cpu().numpy()
        vd_np = var_h.cpu().numpy()
        lp_np = lp_mv.cpu().numpy()
        en_np = ent.cpu().numpy()
        t_np = tn[gi, ki]

        np.add.at(g_all, gi, g_np)
        np.add.at(h_raw, gi, hr_np)
        np.add.at(h_diag, gi, vd_np)
        np.add.at(ll0, gi, lp_np)
        np.add.at(ent0, gi, en_np)
        om = t_np < 60
        if om.any():
            np.add.at(g_open, gi[om], g_np[om])
            np.add.at(n_open, gi[om], 1)

        if (i // bs) % 200 == 0 and i > 0:
            rate = i / (time.time() - t1)
            print(f"  {i}/{P} ({rate:.0f} pos/s)", flush=True)

    dt = time.time() - t1
    print(f"extracted {P} positions in {dt:.1f}s ({P / dt:.0f} pos/s)", flush=True)
    F_bar = (F_sum / max(n_pos_tot, 1)).cpu().numpy().astype(np.float64)
    return dict(
        rows=rows, nv=nv, n_open=n_open,
        g_all=g_all, g_open=g_open, h_raw=h_raw, h_diag=h_diag,
        ll0=ll0, ent0=ent0, F_bar=F_bar,
    )


def eval_scores(name, S_list, diags, own):
    base_all, lone_all, blk_all, sz_all = [], [], [], []
    ws = [0.05, 0.1, 0.15, 0.25, 0.4, 0.6]
    add_V = {w: [] for w in ws}
    for fi, d in enumerate(diags):
        SV, truth, sizes = d["V"], d["truth"], d["sizes"]
        qe, qo = d["query_erow"], d["query_owner"]
        nq = len(truth)
        S = S_list[fi]
        base_all.append(score(SV, truth))
        lone_all.append(score(S, truth))
        sz_all.append(sizes)
        q_blk = np.zeros(nq)
        np.add.at(q_blk, qo, (own[qe] == 0).astype(np.float64))
        blk_all.append(q_blk / np.bincount(qo, minlength=nq))
        Vz, Sz = zs(SV), zs(S)
        for w in ws:
            add_V[w].append(score(Vz + w * Sz, truth))
    base = np.concatenate(base_all)
    lone = np.concatenate(lone_all)
    blk = np.concatenate(blk_all)
    sz = np.concatenate(sz_all)
    best_w = max(ws, key=lambda w: np.concatenate(add_V[w]).mean())
    best_s = np.concatenate(add_V[best_w])
    dV = best_s - base
    allW, allB = blk == 0.0, blk == 1.0
    print(
        f"[{name:24s}] lone={lone.mean():.4f} (@1:{lone[sz==1].mean():.4f} @5:{lone[sz==5].mean():.4f}) | "
        f"V+{best_w:.2f}*S={best_s.mean():.4f} ({dV.mean():+.4f}+-{dV.std()/np.sqrt(len(dV)):.4f}) "
        f"[W:{dV[allW].mean():+.4f} B:{dV[allB].mean():+.4f} @1:{dV[sz==1].mean():+.4f}]",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="../aicup-go-task1/task1v2_seq.npz")
    ap.add_argument("--h1", default="H1_folds.npz")
    ap.add_argument("--diag", default="../aicup-go-t1eval/runs/diag")
    ap.add_argument("--ckpt", default="../kgft/b18c384nbt-humanv0.ckpt")
    ap.add_argument("--kgpy", default="../kgft/kg/python")
    ap.add_argument("--out", default="runs/poladapt")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--bs", type=int, default=512)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"h1_stats_K{a.K}.npz"

    s = np.load(a.seq)
    moves, own = s["moves"], s["own"]
    black = own == 0
    diags = [np.load(Path(a.diag) / f"S_fold{fi}.npz") for fi in range(4)]
    h1_rows = np.unique(np.concatenate([np.concatenate([d["cand_erow"], d["query_erow"]]) for d in diags]))

    if cache.exists():
        print(f"Loading cached {cache}", flush=True)
        st = dict(np.load(cache))
    else:
        dev = "cuda"
        m = KG.load_kg(a.ckpt, a.kgpy, dev).to(dev)
        mr = KG.meta_rows(a.kgpy, dev)
        st = extract(m, mr, moves, black, h1_rows, K=a.K, bs=a.bs, dev=dev)
        np.savez_compressed(cache, **st)
        print(f"Saved {cache}", flush=True)

    rows = st["rows"]
    nv = np.maximum(st["nv"].astype(np.float64), 1.0)
    n_open = np.maximum(st["n_open"].astype(np.float64), 1.0)
    g_all = st["g_all"].astype(np.float64)
    g_open = st["g_open"].astype(np.float64)
    h_raw = st["h_raw"].astype(np.float64)
    h_diag = st["h_diag"].astype(np.float64)
    F_bar = st["F_bar"].astype(np.float64)
    C = F_bar.shape[0]
    f_idx = lambda er: np.searchsorted(rows, er)

    base_v = np.concatenate([score(d["V"], d["truth"]) for d in diags]).mean()
    print(f"Baseline V = {base_v:.4f}", flush=True)

    def cos_eval(name, X_per_game):
        S_list = []
        for d in diags:
            ci, co = f_idx(d["cand_erow"]), d["cand_owner"]
            qi, qo = f_idx(d["query_erow"]), d["query_owner"]
            nc, nq = co.max() + 1, len(d["truth"])
            Xc, Xq = X_per_game[ci], X_per_game[qi]
            mu = Xc.mean(0)
            Xc, Xq = Xc - mu, Xq - mu
            Cm = np.zeros((nc, Xc.shape[1]))
            Qm = np.zeros((nq, Xq.shape[1]))
            np.add.at(Cm, co, Xc); Cm /= np.bincount(co, minlength=nc)[:, None]
            np.add.at(Qm, qo, Xq); Qm /= np.bincount(qo, minlength=nq)[:, None]
            Cm /= np.linalg.norm(Cm, axis=1, keepdims=True) + 1e-9
            Qm /= np.linalg.norm(Qm, axis=1, keepdims=True) + 1e-9
            S_list.append(Qm @ Cm.T)
        eval_scores(name, S_list, diags, own)
        return S_list

    # 1. Control: raw h_mv mean (no policy centering)
    cos_eval("raw_hmv_cos", h_raw / nv[:, None])
    # 2. Policy-centered Fisher score cosine
    cos_eval("fisher_g_cos", g_all / nv[:, None])
    cos_eval("fisher_g_open_cos", g_open / n_open[:, None])

    # 3. Exact Full-Covariance Fisher Whitening: (F_bar + lam*I)^{-1/2} g
    eigvals, eigvecs = np.linalg.eigh(F_bar)
    eigvals = np.maximum(eigvals, 0.0)
    print(f"F_bar eigenvalues: min={eigvals[0]:.4f}, med={np.median(eigvals):.4f}, max={eigvals[-1]:.4f}", flush=True)
    for lam in [0.01, 0.1, 0.5, 2.0, 10.0]:
        inv_sqrt = (eigvecs / np.sqrt(eigvals + lam)[None, :]) @ eigvecs.T
        g_w = (g_all / nv[:, None]) @ inv_sqrt
        cos_eval(f"fisher_white_l{lam}", g_w)

    # 4. Exact Full-Covariance Newton LLR: Delta_w_c = (n_c * F_bar + lam * I)^{-1} g_c
    for lam in [10.0, 50.0, 200.0, 1000.0]:
        S_list = []
        for d in diags:
            ci, co = f_idx(d["cand_erow"]), d["cand_owner"]
            qi, qo = f_idx(d["query_erow"]), d["query_owner"]
            nc, nq = co.max() + 1, len(d["truth"])
            # Center per-move gradient using fold candidate mean (removes global humanv0 bias)
            g_mean = g_all[ci].sum(0) / nv[ci].sum()
            gc_game = g_all[ci] - nv[ci, None] * g_mean[None, :]
            gq_game = g_all[qi] - nv[qi, None] * g_mean[None, :]

            Gc = np.zeros((nc, C)); Nc = np.zeros(nc)
            np.add.at(Gc, co, gc_game); np.add.at(Nc, co, nv[ci])
            Gq = np.zeros((nq, C)); Nq = np.zeros(nq)
            np.add.at(Gq, qo, gq_game); np.add.at(Nq, qo, nv[qi])

            # Solve (Nc_c * F_bar + lam * I) dw_c = Gc_c via eigendecomposition
            Gc_e = Gc @ eigvecs  # [nc, C]
            dw_e = Gc_e / (Nc[:, None] * eigvals[None, :] + lam)
            dw = dw_e @ eigvecs.T  # [nc, C]
            # Quadratic penalty: 0.5 * Nq * (dw_c^T F_bar dw_c)
            quad_c = ((dw_e ** 2) * eigvals[None, :]).sum(1)  # [nc]
            LLR = Gq @ dw.T - 0.5 * Nq[:, None] * quad_c[None, :]
            S_list.append(LLR)
        eval_scores(f"newton_full_LLR_l{lam:g}", S_list, diags, own)

    # 5. Diagonal Fisher Newton LLR (per-candidate diagonal H_diag)
    for lam in [10.0, 50.0, 200.0, 1000.0]:
        S_list = []
        for d in diags:
            ci, co = f_idx(d["cand_erow"]), d["cand_owner"]
            qi, qo = f_idx(d["query_erow"]), d["query_owner"]
            nc, nq = co.max() + 1, len(d["truth"])
            g_mean = g_all[ci].sum(0) / nv[ci].sum()
            gc_game = g_all[ci] - nv[ci, None] * g_mean[None, :]
            gq_game = g_all[qi] - nv[qi, None] * g_mean[None, :]

            Gc = np.zeros((nc, C)); Hc = np.zeros((nc, C))
            np.add.at(Gc, co, gc_game); np.add.at(Hc, co, h_diag[ci])
            Gq = np.zeros((nq, C)); Hq = np.zeros((nq, C))
            np.add.at(Gq, qo, gq_game); np.add.at(Hq, qo, h_diag[qi])

            dw = Gc / (Hc + lam)
            LLR = Gq @ dw.T - 0.5 * Hq @ (dw ** 2).T
            S_list.append(LLR)
        eval_scores(f"newton_diag_LLR_l{lam:g}", S_list, diags, own)


if __name__ == "__main__":
    main()
