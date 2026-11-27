"""E-159 Gate Test: Fable's Reverse Search (test/val players as OPPONENTS in 769k training games!).

Uses E-152's symmetric 5-model ZERO-SHOT 44k-Fox SeqAgg ensemble (runs/seqoid_zs5_g):
1. Embeds valq_own (43,725 rows) and test_own (10,000 rows) if not already saved.
2. Builds per-question L2-normalised own prototypes for val (4,000), public (400), private (400).
3. Estimates each prototype's background mean/std against a 20k random sample of trall_opp (Z-norm),
   so 5-game question prototypes and 100-game training prototypes are on the EXACT same scale!
4. Routes every one of the 769,280 trall_opp games to its TOP-1 prototype in [6,321 train_W + Q_protos]
   (done separately for val / public / private, matching pool size = 400 questions at a time for fair rho!).
5. Reports:
   - Hit ratio rho = (hits per test question) / (hits per val question) by N and Z-threshold!
   - Precision of landing games' folder-owner rank vs true val question rank!
   - Saves rev_val.npz / rev_pub.npz / rev_priv.npz for immediate 5-fold player-grouped stacker test!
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
    run = Path("runs/seqoid_zs5_g")
    out = Path("runs/revsearch")
    out.mkdir(parents=True, exist_ok=True)

    d = np.load("task2_seq.npz")
    moves, group, label = d["moves"], d["group"], d["label"].astype(np.int64)
    hd_all = d["hd"] if "hd" in d.files else None
    black = d["black"].astype(bool)
    uval = np.unique(d["val_rows"])
    test_rows = np.flatnonzero(group >= 2)
    val_rows, val_owner, val_truth, val_sizes = d["val_rows"], d["val_owner"], d["val_truth"].astype(int), d["val_sizes"].astype(int)
    te_owner = d["test_owner"]

    # 1. Embed valq_own and test_own with the 5 zero-shot checkpoints if missing
    need = [(n, r) for n, r in [("valq_own", uval), ("test_own", test_rows)] if not (run / f"pred_{n}.npz").exists()]
    if need:
        data_own = make_data(Path("runs/t2dump_own"), moves, (1 - black.astype(np.int64)), hd=hd_all)
        models = [load_pretrained(c, dev) for c in CKPTS]
        for name, r in need:
            t1 = time.time()
            acc = None
            for m in models:
                e = embed_rows_t2(m, data_own, r, dev, bs=768, base_only=False)
                acc = e if acc is None else (acc + e)
            acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-8
            np.savez(run / f"tmp_{name}.npz", rows=r, emb=acc.astype(np.float16))
            os.replace(run / f"tmp_{name}.npz", run / f"pred_{name}.npz")
            print(f"embedded {name}: {len(r)} rows in {time.time()-t1:.1f}s", flush=True)
        del models
        torch.cuda.empty_cache()

    # 2. Load train W (6,321 classes), valq_own, test_own, and all 769,280 trall_opp
    W_tr = np.load(run / "classes.npz")["W"].astype(np.float32)
    W_tr /= np.linalg.norm(W_tr, axis=1, keepdims=True) + 1e-8
    n_tr_cls = len(W_tr)

    def load_emb_map(path):
        z = np.load(path)
        e = z["emb"].astype(np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-8
        return z["rows"], e

    vr, ve = load_emb_map(run / "pred_valq_own.npz")
    tr_r, te_e = load_emb_map(run / "pred_test_own.npz")

    # Build val question prototypes [4000, 256]
    v_pos = np.searchsorted(vr, val_rows)
    assert np.array_equal(vr[v_pos], val_rows)
    V_proto = np.zeros((4000, 256), np.float32)
    np.add.at(V_proto, val_owner, ve[v_pos])
    V_proto /= np.linalg.norm(V_proto, axis=1, keepdims=True) + 1e-8

    # Build public & private question prototypes [400, 256] each + sizes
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

    # Load 769,280 trall_opp
    zs = [np.load(run / f"pred_trall_opp_{j}.npz") for j in range(8)]
    q_rows = np.concatenate([z["rows"] for z in zs])
    q_emb = np.concatenate([z["emb"] for z in zs])
    q_lab = label[q_rows]
    q_hd = d["hd"][q_rows]
    q_blk = black[q_rows]
    print(f"loaded {len(q_rows)} trall_opp, W_tr={W_tr.shape}, V={V_proto.shape}, Pub={Pub_proto.shape}, Priv={Priv_proto.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Background cohort (20,000 random trall_opp games) for prototype Z-norm
    bg_idx = np.random.default_rng(42).choice(len(q_rows), 20000, replace=False)
    BG = torch.from_numpy(q_emb[bg_idx].astype(np.float32)).to(dev)
    BG = BG / BG.norm(dim=1, keepdim=True).clamp(min=1e-6)

    def run_pool(name, Q_proto):
        """Route all 769,280 trall_opp games to top-1 in [W_tr (6321) + Q_proto (400)] using Z-norm."""
        G = torch.from_numpy(np.vstack([W_tr, Q_proto])).to(dev)  # [6321 + nq, 256]
        # Compute per-prototype background mean & std on BG
        bg_sim = BG @ G.T  # [20000, n_g]
        mu = bg_sim.mean(0)
        sd = bg_sim.std(0).clamp(min=1e-4)

        nq = len(Q_proto)
        top_g = np.empty(len(q_rows), np.int32)
        top_z = np.empty(len(q_rows), np.float32)
        top_c = np.empty(len(q_rows), np.float32)
        top_z2 = np.empty(len(q_rows), np.float32)
        for i in range(0, len(q_rows), 32768):
            x = torch.from_numpy(q_emb[i:i+32768].astype(np.float32)).to(dev)
            x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-6)
            sim = x @ G.T
            z = (sim - mu) / sd
            zv, zi = z.topk(2, dim=1)
            cv = torch.gather(sim, 1, zi[:, :1]).squeeze(1)
            top_g[i:i+len(x)] = zi[:, 0].cpu().numpy()
            top_z[i:i+len(x)] = zv[:, 0].cpu().numpy()
            top_z2[i:i+len(x)] = zv[:, 1].cpu().numpy()
            top_c[i:i+len(x)] = cv.cpu().numpy()
        hit_q = top_g >= n_tr_cls
        q_idx = top_g[hit_q] - n_tr_cls
        return {
            "q_idx": q_idx, "z1": top_z[hit_q], "z2": top_z2[hit_q], "c1": top_c[hit_q],
            "owner_rank": q_lab[hit_q], "hd": q_hd[hit_q], "black": q_blk[hit_q],
        }

    # Run public (400), private (400), and val in 10 non-overlapping chunks of 400 (exact same gallery size 6321+400!)
    res_pub = run_pool("public", Pub_proto)
    res_priv = run_pool("private", Priv_proto)
    val_parts = []
    for k in range(10):
        r = run_pool(f"val_{k}", V_proto[k*400:(k+1)*400])
        r["q_idx"] = r["q_idx"] + k * 400
        val_parts.append(r)
    res_val = {key: np.concatenate([p[key] for p in val_parts]) for key in val_parts[0]}

    # Save raw hits for stacker
    np.savez(out / "rev_hits_val.npz", **res_val)
    np.savez(out / "rev_hits_pub.npz", **res_pub)
    np.savez(out / "rev_hits_priv.npz", **res_priv)

    # Print comprehensive diagnostics: hit rate, rho, and precision vs true val rank!
    print("\n=== REVERSE SEARCH LANDING DIAGNOSTICS (gallery = 6321 train + 400 questions, Z-norm top-1) ===")
    for zth in [4.5, 5.0, 5.5, 6.0, 6.5, 7.0]:
        mv = res_val["z1"] >= zth
        mp = res_pub["z1"] >= zth
        mr = res_priv["z1"] >= zth
        hv = mv.sum() / 4000.0
        hp = mp.sum() / 400.0
        hr = mr.sum() / 400.0
        rho_p = hp / max(hv, 1e-6)
        rho_r = hr / max(hv, 1e-6)
        # Val precision: matched folder owner's rank vs true val question rank
        if mv.sum() > 0:
            tr_r = val_truth[res_val["q_idx"][mv]]
            ow_r = res_val["owner_rank"][mv]
            adj1 = (np.abs(ow_r - tr_r) <= 1).mean()
            ex = (ow_r == tr_r).mean()
            q_cov = len(np.unique(res_val["q_idx"][mv])) / 4000.0
            p_cov = len(np.unique(res_pub["q_idx"][mp])) / 400.0
            r_cov = len(np.unique(res_priv["q_idx"][mr])) / 400.0
        else:
            adj1 = ex = q_cov = p_cov = r_cov = 0.0
        print(f"Z>={zth:.1f}: val={hv:6.2f}/q (cov {q_cov:.3f}, <=1 {adj1:.3f}, ex {ex:.3f}) | "
              f"pub={hp:6.2f}/q (cov {p_cov:.3f}, rho={rho_p:.2f}) | "
              f"priv={hr:6.2f}/q (cov {r_cov:.3f}, rho={rho_r:.2f})")

    # Also breakdown by N at Z>=6.0
    print("\n=== BY QUESTION SIZE N (at Z >= 6.0) ===")
    for n in [5, 10, 15, 20]:
        mv = (res_val["z1"] >= 6.0) & (val_sizes[res_val["q_idx"]] == n)
        mp = (res_pub["z1"] >= 6.0) & (pub_sz[res_pub["q_idx"]] == n)
        mr = (res_priv["z1"] >= 6.0) & (priv_sz[res_priv["q_idx"]] == n)
        nv, np_, nr_ = (val_sizes == n).sum(), (pub_sz == n).sum(), (priv_sz == n).sum()
        hv, hp, hr = mv.sum() / nv, mp.sum() / np_, mr.sum() / nr_
        adj1 = (np.abs(res_val["owner_rank"][mv] - val_truth[res_val["q_idx"][mv]]) <= 1).mean() if mv.sum() else 0.0
        print(f"N={n:2d}: val={hv:5.2f}/q (<=1 {adj1:.3f}) | pub={hp:5.2f}/q (rho={hp/max(hv,1e-6):.2f}) | priv={hr:5.2f}/q (rho={hr/max(hv,1e-6):.2f})")

    print(f"\nDone in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
