"""E-159v2: Full-Power Symmetric Reverse Search with:
1. Full 963,579-game landing pool (group==0 train + group==1 val folders = +25% more hits!).
   - For Public (400) & Private (400): searches ALL 963,579 games against [7,903 W_full + 400 Q_proto].
   - For Val (4,000, in 10 chunks of 400): strictly leak-free! Excludes chunk players from both
     competing gallery W_full AND searchable landing games!
2. Round 2 Query Expansion (QE): averages high-confidence Round 1 landed games (Z >= 6.5, dm >= 0.5)
   back into each question's prototype, re-normalizes Z-stats, and re-routes to find 2x more hits
   (especially huge for N=5 and N=10!).
3. Saves exact `game_row` for every landed game -> immediately unlocks:
   - Handicap-adjusted owner rank,
   - Conditional winrate/lead (once E-160 winlead_k8.npz finishes!),
   - Landed-game `kgft` policy feature expansion!
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch

from seqoid import embed_rows_t2, make_data
from seqoid_zs import load_pretrained

CKPTS = [
    "runs/seqagg_v2b_44k_s0_fullft/best.pt",
    "runs/seqagg_v2_44k_s0_fullft/best.pt",
    "runs/seqagg_v2_44k_s1_fullft/best.pt",
    "runs/seqagg_v2_44k_s2_fullft/best.pt",
    "runs/seqagg_v2_44k_s3m03/best.pt",
]


def main():
    t0 = time.time()
    dev = "cuda"
    run_g = Path("runs/seqoid_zs5_g")
    run_f = Path("runs/seqoid_zs5_f")
    out = Path("runs/revsearch_v2")
    out.mkdir(parents=True, exist_ok=True)

    d = np.load("task2_seq.npz")
    moves, group, label = d["moves"], d["group"], d["label"].astype(np.int64)
    player = np.load("task2_player.npy").astype(np.int64)
    hd_all = d["hd"]
    black = d["black"].astype(bool)
    val_rows, val_owner, val_truth, val_sizes = d["val_rows"], d["val_owner"], d["val_truth"].astype(int), d["val_sizes"].astype(int)
    te_owner = d["test_owner"]

    # 1. Embed ALL group==1 (194,299) opp rows if not already saved
    val_all_rows = np.flatnonzero(group == 1)
    va_opp_path = run_f / "pred_valall_opp.npz"
    if not va_opp_path.exists():
        print(f"Embedding all {len(val_all_rows)} group==1 opp rows with 5 zs models...", flush=True)
        data_opp = make_data(Path("runs/t2dump_opp"), moves, black.astype(np.int64), hd=hd_all)
        models = [load_pretrained(c, dev) for c in CKPTS]
        t1 = time.time()
        acc = None
        for m in models:
            e = embed_rows_t2(m, data_opp, val_all_rows, dev, bs=768, base_only=False)
            acc = e if acc is None else (acc + e)
        acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-8
        tmp = run_f / "tmp_valall_opp.npz"
        np.savez(tmp, rows=val_all_rows, emb=acc.astype(np.float16))
        os.replace(tmp, va_opp_path)
        print(f"Embedded valall_opp ({len(val_all_rows)} rows) in {time.time()-t1:.1f}s", flush=True)
        del models
        torch.cuda.empty_cache()

    # 2. Load full 7,903-class gallery W_full + player IDs
    cf = np.load(run_f / "classes.npz")
    W_full = cf["W"].astype(np.float32)
    W_full /= np.linalg.norm(W_full, axis=1, keepdims=True) + 1e-8
    W_cls = cf["cls_players"].astype(np.int64)  # player ID of each row in W_full

    def load_emb_map(path):
        z = np.load(path)
        e = z["emb"].astype(np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-8
        return z["rows"], e

    vr, ve = load_emb_map(run_g / "pred_valq_own.npz")
    tr_r, te_e = load_emb_map(run_g / "pred_test_own.npz")

    # Build val question prototypes [4000, 256] + each val question's true player ID
    v_pos = np.searchsorted(vr, val_rows)
    assert np.array_equal(vr[v_pos], val_rows)
    V_proto = np.zeros((4000, 256), np.float32)
    np.add.at(V_proto, val_owner, ve[v_pos])
    V_proto /= np.linalg.norm(V_proto, axis=1, keepdims=True) + 1e-8
    val_q_player = np.empty(4000, np.int64)
    for r, o in zip(val_rows, val_owner):
        val_q_player[o] = player[r]

    def build_test_protos(gid):
        m = group[tr_r] == gid
        ow = te_owner[tr_r[m]]
        nq = int(ow.max()) + 1
        P = np.zeros((nq, 256), np.float32)
        np.add.at(P, ow, te_e[m])
        P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
        sz = np.bincount(ow, minlength=nq)
        return P, sz

    Pub_proto, pub_sz = build_test_protos(2)
    Priv_proto, priv_sz = build_test_protos(3)

    # 3. Load ALL 963,579 searchable opp games (769,280 train + 194,299 val)
    zs = [np.load(run_g / f"pred_trall_opp_{j}.npz") for j in range(8)] + [np.load(va_opp_path)]
    q_rows = np.concatenate([z["rows"] for z in zs])
    q_emb = np.concatenate([z["emb"] for z in zs])
    q_lab = label[q_rows]
    q_pl = player[q_rows]
    q_hd = hd_all[q_rows]
    q_blk = black[q_rows]
    print(f"Loaded {len(q_rows)} searchable opp games (train+val), W_full={W_full.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Background cohort (25,000 random games) for prototype Z-norm
    bg_idx = np.random.default_rng(42).choice(len(q_rows), 25000, replace=False)
    BG = torch.from_numpy(q_emb[bg_idx].astype(np.float32)).to(dev)
    BG = BG / BG.norm(dim=1, keepdim=True).clamp(min=1e-6)

    def route_once(W_comp, Q_proto, allowed_mask):
        """Route all allowed opp games to top-1 in [W_comp + Q_proto] using Z-norm."""
        n_w = len(W_comp)
        G = torch.from_numpy(np.vstack([W_comp, Q_proto])).to(dev)
        bg_sim = BG @ G.T
        mu = bg_sim.mean(0)
        sd = bg_sim.std(0).clamp(min=1e-4)

        idx_all = np.flatnonzero(allowed_mask)
        N_a = len(idx_all)
        top_g = np.empty(N_a, np.int32)
        top_z = np.empty(N_a, np.float32)
        top_z2 = np.empty(N_a, np.float32)
        top_c = np.empty(N_a, np.float32)
        for s in range(0, N_a, 32768):
            e = min(N_a, s + 32768)
            x = torch.from_numpy(q_emb[idx_all[s:e]].astype(np.float32)).to(dev)
            x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-6)
            sim = x @ G.T
            z = (sim - mu) / sd
            zv, zi = z.topk(2, dim=1)
            cv = torch.gather(sim, 1, zi[:, :1]).squeeze(1)
            top_g[s:e] = zi[:, 0].cpu().numpy()
            top_z[s:e] = zv[:, 0].cpu().numpy()
            top_z2[s:e] = zv[:, 1].cpu().numpy()
            top_c[s:e] = cv.cpu().numpy()
        hit_q = top_g >= n_w
        hit_idx = idx_all[hit_q]
        return {
            "q_idx": (top_g[hit_q] - n_w).astype(np.int32),
            "hit_pos": hit_idx.astype(np.int32),
            "game_row": q_rows[hit_idx].astype(np.int32),
            "z1": top_z[hit_q],
            "z2": top_z2[hit_q],
            "c1": top_c[hit_q],
            "owner_rank": q_lab[hit_idx].astype(np.int8),
            "hd": q_hd[hit_idx].astype(np.int8),
            "black": q_blk[hit_idx],
        }

    def run_pool_with_qe(W_comp, Q_proto, Q_sizes, allowed_mask):
        r1 = route_once(W_comp, Q_proto, allowed_mask)
        # Round 2 Query Expansion using high-conf Round 1 hits (Z >= 6.5, dm >= 0.5)
        dm1 = r1["z1"] - r1["z2"]
        sel = (r1["z1"] >= 6.5) & (dm1 >= 0.5)
        P_qe = Q_proto * Q_sizes[:, None].astype(np.float32)
        if sel.any():
            w = np.clip((r1["z1"][sel] - 5.5) / 2.0, 0.25, 1.5).astype(np.float32)
            e_hit = q_emb[r1["hit_pos"][sel]].astype(np.float32)
            e_hit /= np.linalg.norm(e_hit, axis=1, keepdims=True) + 1e-8
            np.add.at(P_qe, r1["q_idx"][sel], e_hit * w[:, None])
        P_qe /= np.linalg.norm(P_qe, axis=1, keepdims=True) + 1e-8
        r2 = route_once(W_comp, P_qe, allowed_mask)
        return r1, r2

    # Public & Private (full 963,579 games, full 7,903 W_full!)
    all_ok = np.ones(len(q_rows), dtype=bool)
    pub_r1, pub_r2 = run_pool_with_qe(W_full, Pub_proto, pub_sz, all_ok)
    priv_r1, priv_r2 = run_pool_with_qe(W_full, Priv_proto, priv_sz, all_ok)
    print(f"Public & Private R1+R2 done ({time.time()-t0:.1f}s)", flush=True)

    # Val: partition the ~1,470 unique val players RANDOMLY into 10 folds (~400 questions each, balanced across all 10 ranks!)
    # Strictly exclude each fold's players from BOTH competing gallery W_full AND searchable landing games q_rows!
    uniq_vpl = np.unique(val_q_player)
    perm_vpl = np.random.default_rng(123).permutation(uniq_vpl)
    pl_folds = np.array_split(perm_vpl, 10)
    val_r1_parts, val_r2_parts = [], []
    for f_idx, chunk_pls in enumerate(pl_folds):
        q_sel = np.flatnonzero(np.isin(val_q_player, chunk_pls))
        w_keep = ~np.isin(W_cls, chunk_pls)
        q_keep = ~np.isin(q_pl, chunk_pls)
        r1, r2 = run_pool_with_qe(W_full[w_keep], V_proto[q_sel], val_sizes[q_sel], q_keep)
        r1["q_idx"] = q_sel[r1["q_idx"]].astype(np.int32)
        r2["q_idx"] = q_sel[r2["q_idx"]].astype(np.int32)
        val_r1_parts.append(r1)
        val_r2_parts.append(r2)
    print(f"All 10 random player-fold Val chunks R1+R2 done ({time.time()-t0:.1f}s)", flush=True)

    def concat_parts(parts):
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    val_r1 = concat_parts(val_r1_parts)
    val_r2 = concat_parts(val_r2_parts)

    # Report R1 vs R2 diagnostics
    for tag, vr_d, pub_d, priv_d in [("R1 (963k)", val_r1, pub_r1, priv_r1), ("R2 (+QE)", val_r2, pub_r2, priv_r2)]:
        print(f"\n=== {tag} ===", flush=True)
        for zth, dmth in [(5.5, 0.3), (6.0, 0.5), (6.5, 0.5), (7.0, 0.5)]:
            mv = (vr_d["z1"] >= zth) & ((vr_d["z1"] - vr_d["z2"]) >= dmth)
            mpub = (pub_d["z1"] >= zth) & ((pub_d["z1"] - pub_d["z2"]) >= dmth)
            mpriv = (priv_d["z1"] >= zth) & ((priv_d["z1"] - priv_d["z2"]) >= dmth)
            hv = mv.sum() / 4000
            hpub = mpub.sum() / 400
            hpriv = mpriv.sum() / 400
            cov_v = len(np.unique(vr_d["q_idx"][mv])) / 4000
            cov_pub = len(np.unique(pub_d["q_idx"][mpub])) / 400
            cov_priv = len(np.unique(priv_d["q_idx"][mpriv])) / 400
            diff = np.abs(vr_d["owner_rank"][mv] - val_truth[vr_d["q_idx"][mv]])
            w1 = (diff <= 1).mean() if mv.any() else 0.0
            ex = (diff == 0).mean() if mv.any() else 0.0
            print(f"  Z>={zth:.1f} dm>={dmth:.1f}: val {hv:.2f}/q (cov {100*cov_v:.1f}%, <=1 {100*w1:.1f}%, ex {100*ex:.1f}%) | "
                  f"pub {hpub:.2f}/q (cov {100*cov_pub:.1f}%, rho={hpub/max(hv,1e-6):.2f}) | "
                  f"priv {hpriv:.2f}/q (cov {100*cov_priv:.1f}%, rho={hpriv/max(hv,1e-6):.2f})", flush=True)

    # Save compactly (drop hit_pos)
    for name, dct in [("val_r1", val_r1), ("pub_r1", pub_r1), ("priv_r1", priv_r1),
                      ("val_r2", val_r2), ("pub_r2", pub_r2), ("priv_r2", priv_r2)]:
        save_d = {k: v for k, v in dct.items() if k != "hit_pos"}
        np.savez_compressed(out / f"rev_{name}.npz", **save_d)
    print(f"Saved all revsearch_v2 hits to {out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
