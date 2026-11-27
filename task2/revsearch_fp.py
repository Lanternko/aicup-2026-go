"""E-159v3: Independent 2nd-Trunk Reverse Search using 3 zero-shot 44k-Fox checkpoints trained on
`kgid_foxpol` (runs/seqagg_fp_v2_s{0,1,2}_fullft/best.pt on gpu5090)!

100% zero-leakage (never saw a single competition game).
Searches ALL 963,579 games (train + val) with random 10-fold val player splits (identical to revsearch_v2.py).
Saves runs/revsearch_fp/rev_{val,pub,priv}_{r1,r2}.npz so we can combine Z-scores across TWO
independent KataGo trunks (`kgid1` zs5 + `kgid_foxpol` fp_zs3) + winlead_k8 conditioning!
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
    "runs/seqagg_fp_v2_s0_fullft/best.pt",
    "runs/seqagg_fp_v2_s1_fullft/best.pt",
    "runs/seqagg_fp_v2_s2_fullft/best.pt",
]


def embed_avg(models, data, rows, dev, path: Path, bs=768):
    if path.exists():
        z = np.load(path)
        return z["rows"], z["emb"]
    t1 = time.time()
    acc = None
    for m in models:
        e = embed_rows_t2(m, data, rows, dev, bs=bs, base_only=False)
        acc = e if acc is None else (acc + e)
    acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-8
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, rows=rows, emb=acc.astype(np.float16))
    os.replace(tmp, path)
    print(f"Embedded {path.name}: {len(rows)} rows in {time.time()-t1:.1f}s", flush=True)
    return rows, acc.astype(np.float16)


def main():
    t0 = time.time()
    dev = "cuda"
    cache = Path("runs/seqoid_fp_zs3")
    cache.mkdir(parents=True, exist_ok=True)
    out = Path("runs/revsearch_fp")
    out.mkdir(parents=True, exist_ok=True)

    d = np.load("task2_seq.npz")
    moves, group, label = d["moves"], d["group"], d["label"].astype(np.int64)
    player = np.load("task2_player.npy").astype(np.int64)
    hd_all = d["hd"]
    black = d["black"].astype(bool)
    val_rows, val_owner, val_truth, val_sizes = d["val_rows"], d["val_owner"], d["val_truth"].astype(int), d["val_sizes"].astype(int)
    te_owner = d["test_owner"]

    uval = np.unique(val_rows)
    test_rows = np.flatnonzero(group >= 2)
    all_own_rows = np.flatnonzero(group <= 1)  # 963,579 rows to build 7,903 full W_full prototypes!
    all_opp_rows = np.flatnonzero(group <= 1)  # 963,579 searchable opp games!

    need_any = any(not (cache / f).exists() for f in [
        "emb_valq_own.npz", "emb_test_own.npz", "W_full.npz", "emb_all_opp_0.npz", "emb_all_opp_1.npz"
    ])
    models = [load_pretrained(c, dev) for c in CKPTS] if need_any else None

    if need_any:
        data_own = make_data(Path("runs/t2dump_foxpol_own"), moves, (1 - black.astype(np.int64)), hd=hd_all)
        embed_avg(models, data_own, uval, dev, cache / "emb_valq_own.npz")
        embed_avg(models, data_own, test_rows, dev, cache / "emb_test_own.npz")

        # Build 7,903-class W_full directly from all group<=1 own rows (streaming in 2 chunks to save RAM)
        if not (cache / "W_full.npz").exists():
            # Use same cls_players as seqoid_fp_v2
            W_cls = np.load("runs/seqoid_fp_v2/classes.npz")["cls_players"].astype(np.int64)
            cls_of = np.full(player.max() + 2, -1, np.int64)
            cls_of[W_cls] = np.arange(len(W_cls))
            W_sum = np.zeros((len(W_cls), 256), np.float32)
            mid = len(all_own_rows) // 2
            for part_rows in (all_own_rows[:mid], all_own_rows[mid:]):
                acc = None
                for m in models:
                    e = embed_rows_t2(m, data_own, part_rows, dev, bs=768, base_only=False)
                    acc = e if acc is None else (acc + e)
                acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-8
                c = cls_of[player[part_rows]]
                ok = c >= 0
                np.add.at(W_sum, c[ok], acc[ok])
            W_sum /= np.linalg.norm(W_sum, axis=1, keepdims=True) + 1e-8
            np.savez(cache / "W_full.npz", W=W_sum.astype(np.float32), cls_players=W_cls)
            print(f"Built W_full {W_sum.shape} in {time.time()-t0:.1f}s", flush=True)

        data_opp = make_data(Path("runs/t2dump_foxpol_opp"), moves, black.astype(np.int64), hd=hd_all)
        mid = len(all_opp_rows) // 2
        embed_avg(models, data_opp, all_opp_rows[:mid], dev, cache / "emb_all_opp_0.npz")
        embed_avg(models, data_opp, all_opp_rows[mid:], dev, cache / "emb_all_opp_1.npz")
        del models
        torch.cuda.empty_cache()

    cf = np.load(cache / "W_full.npz")
    W_full = cf["W"].astype(np.float32)
    W_full /= np.linalg.norm(W_full, axis=1, keepdims=True) + 1e-8
    W_cls = cf["cls_players"].astype(np.int64)

    def load_emb_map(path):
        z = np.load(path)
        e = z["emb"].astype(np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-8
        return z["rows"], e

    vr, ve = load_emb_map(cache / "emb_valq_own.npz")
    tr_r, te_e = load_emb_map(cache / "emb_test_own.npz")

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

    z0, z1 = np.load(cache / "emb_all_opp_0.npz"), np.load(cache / "emb_all_opp_1.npz")
    q_rows = np.concatenate([z0["rows"], z1["rows"]])
    q_emb = np.concatenate([z0["emb"], z1["emb"]])
    q_lab = label[q_rows]
    q_pl = player[q_rows]
    q_hd = hd_all[q_rows]
    q_blk = black[q_rows]

    bg_idx = np.random.default_rng(42).choice(len(q_rows), 25000, replace=False)
    BG = torch.from_numpy(q_emb[bg_idx].astype(np.float32)).to(dev)
    BG = BG / BG.norm(dim=1, keepdim=True).clamp(min=1e-6)

    def route_once(W_comp, Q_proto, allowed_mask):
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
            "z1": top_z[hit_q], "z2": top_z2[hit_q], "c1": top_c[hit_q],
            "owner_rank": q_lab[hit_idx].astype(np.int8),
            "hd": q_hd[hit_idx].astype(np.int8), "black": q_blk[hit_idx],
        }

    def run_pool_with_qe(W_comp, Q_proto, Q_sizes, allowed_mask):
        r1 = route_once(W_comp, Q_proto, allowed_mask)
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

    all_ok = np.ones(len(q_rows), dtype=bool)
    pub_r1, pub_r2 = run_pool_with_qe(W_full, Pub_proto, pub_sz, all_ok)
    priv_r1, priv_r2 = run_pool_with_qe(W_full, Priv_proto, priv_sz, all_ok)

    # Exact same random player fold seed=123 as revsearch_v2.py!
    uniq_vpl = np.unique(val_q_player)
    perm_vpl = np.random.default_rng(123).permutation(uniq_vpl)
    pl_folds = np.array_split(perm_vpl, 10)
    val_r1_parts, val_r2_parts = [], []
    for chunk_pls in pl_folds:
        q_sel = np.flatnonzero(np.isin(val_q_player, chunk_pls))
        w_keep = ~np.isin(W_cls, chunk_pls)
        q_keep = ~np.isin(q_pl, chunk_pls)
        r1, r2 = run_pool_with_qe(W_full[w_keep], V_proto[q_sel], val_sizes[q_sel], q_keep)
        r1["q_idx"] = q_sel[r1["q_idx"]].astype(np.int32)
        r2["q_idx"] = q_sel[r2["q_idx"]].astype(np.int32)
        val_r1_parts.append(r1)
        val_r2_parts.append(r2)

    val_r1 = {k: np.concatenate([p[k] for p in val_r1_parts]) for k in val_r1_parts[0]}
    val_r2 = {k: np.concatenate([p[k] for p in val_r2_parts]) for k in val_r2_parts[0]}

    for tag, vr_d, pub_d, priv_d in [("fp_zs3 R1 (963k)", val_r1, pub_r1, priv_r1), ("fp_zs3 R2 (+QE)", val_r2, pub_r2, priv_r2)]:
        print(f"\n=== {tag} ===", flush=True)
        for zth, dmth in [(5.5, 0.3), (6.0, 0.5), (6.5, 0.5), (7.0, 0.5)]:
            mv = (vr_d["z1"] >= zth) & ((vr_d["z1"] - vr_d["z2"]) >= dmth)
            mpub = (pub_d["z1"] >= zth) & ((pub_d["z1"] - pub_d["z2"]) >= dmth)
            mpriv = (priv_d["z1"] >= zth) & ((priv_d["z1"] - priv_d["z2"]) >= dmth)
            hv, hpub, hpriv = mv.sum() / 4000, mpub.sum() / 400, mpriv.sum() / 400
            cov_v = len(np.unique(vr_d["q_idx"][mv])) / 4000
            cov_pub = len(np.unique(pub_d["q_idx"][mpub])) / 400
            cov_priv = len(np.unique(priv_d["q_idx"][mpriv])) / 400
            diff = np.abs(vr_d["owner_rank"][mv] - val_truth[vr_d["q_idx"][mv]])
            w1 = (diff <= 1).mean() if mv.any() else 0.0
            ex = (diff == 0).mean() if mv.any() else 0.0
            print(f"  Z>={zth:.1f} dm>={dmth:.1f}: val {hv:.2f}/q (cov {100*cov_v:.1f}%, <=1 {100*w1:.1f}%, ex {100*ex:.1f}%) | "
                  f"pub {hpub:.2f}/q (cov {100*cov_pub:.1f}%, rho={hpub/max(hv,1e-6):.2f}) | "
                  f"priv {hpriv:.2f}/q (cov {100*cov_priv:.1f}%, rho={hpriv/max(hv,1e-6):.2f})", flush=True)

    for name, dct in [("val_r1", val_r1), ("pub_r1", pub_r1), ("priv_r1", priv_r1),
                      ("val_r2", val_r2), ("pub_r2", pub_r2), ("priv_r2", priv_r2)]:
        np.savez_compressed(out / f"rev_{name}.npz", **{k: v for k, v in dct.items() if k != "hit_pos"})
    print(f"Saved revsearch_fp to {out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
