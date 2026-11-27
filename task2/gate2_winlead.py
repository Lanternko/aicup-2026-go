"""Gate Test 2: Measure conditional winrate & final scoreLead (from KataGo b18 value_head)
given delta = target_rank - opp_rank on high-confidence matched validation games, plus exact
RTX 5090 throughput for full 973k-game extraction.
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F

import kgft as KG


def eval_final_positions(model, meta, moves, rows, dev="cuda", bs=512):
    """Evaluate KataGo b18 value_head at turn = n_moves - 1 (and midgame t = n//2) for each row."""
    n_rows = len(rows)
    n_moves = (moves[rows] != KG.PAD).sum(1)
    # 2 positions per game: midgame (n//2) and final (n-1)
    K = 2
    B_out = np.empty((n_rows, K, 361), np.uint8)
    M_out = np.empty((n_rows, K), np.int16)
    P_out = np.empty((n_rows, K, 5), np.int16)
    Ko_out = np.empty((n_rows, K), np.int16)
    T_out = np.empty((n_rows, K), np.int16)
    keep = np.stack([np.maximum(0, n_moves // 2), np.maximum(0, n_moves - 1)], axis=1).astype(np.int32)
    t0 = time.time()
    for i in range(n_rows):
        n = int(n_moves[i])
        if n < 2:
            B_out[i] = 0
            T_out[i] = 0
            P_out[i] = -1
            Ko_out[i] = -1
            continue
        KG._kg_one(moves[rows[i]], n, keep[i], B_out[i], M_out[i], P_out[i], Ko_out[i], T_out[i])
    t_replay = time.time() - t0

    # Flatten to [n_rows*K, ...]
    Bf = B_out.reshape(-1, 361)
    Pf = P_out.reshape(-1, 5)
    Kof = Ko_out.reshape(-1)
    Tf = T_out.reshape(-1)
    Ntot = len(Tf)
    wr_b = np.empty(Ntot, np.float32)
    lead_b = np.empty(Ntot, np.float32)

    t1 = time.time()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, Ntot, bs):
            j = min(Ntot, i + bs)
            bt = torch.from_numpy(Bf[i:j]).to(dev, non_blocking=True)
            pt = torch.from_numpy(Pf[i:j]).to(dev, non_blocking=True)
            kot = torch.from_numpy(Kof[i:j]).to(dev, non_blocking=True)
            tt = torch.from_numpy(Tf[i:j]).to(dev, non_blocking=True)
            sp, gl, mt = KG.kg_inputs(bt, pt, kot, tt, meta)
            outs = model(sp, gl, input_meta=mt)
            # outs is tuple of heads -> outs[0] is main head tuple
            main = outs[0]
            out_val = main[1].float()       # [B, 3]: win, loss, noresult (side-to-move POV)
            out_misc = main[2].float()      # [B, 10]: [:, 0] = scoremean / 20
            probs = F.softmax(out_val, dim=1)
            win_stm = probs[:, 0] + 0.5 * probs[:, 2]
            score_stm = out_misc[:, 0] * 20.0
            # Convert side-to-move -> Black POV (t even => Black to move)
            is_b = (tt % 2 == 0)
            wr_b[i:j] = torch.where(is_b, win_stm, 1.0 - win_stm).cpu().numpy()
            lead_b[i:j] = torch.where(is_b, score_stm, -score_stm).cpu().numpy()
    t_gpu = time.time() - t1
    print(f"Eval {Ntot} positions ({n_rows} games x {K}): replay={t_replay:.1f}s, gpu={t_gpu:.2f}s "
          f"({Ntot/t_gpu:.0f} pos/s => 973k x K=8 = {973000*8/(Ntot/t_gpu)/60:.1f} min, "
          f"973k x K=48 = {973000*48/(Ntot/t_gpu)/3600:.2f} hr)", flush=True)
    return wr_b.reshape(n_rows, K), lead_b.reshape(n_rows, K)


def main():
    dev = "cuda"
    t0 = time.time()
    m = KG.load_kg("../kgft/b18c384nbt-humanv0.ckpt", "../kgft/kg/python", "cpu").to(dev).eval()
    meta = KG.meta_rows("../kgft/kg/python", dev)
    print(f"Loaded KataGo b18 on {dev} in {time.time()-t0:.1f}s", flush=True)

    d = np.load("task2_seq.npz")
    moves, black, hd = d["moves"], d["black"].astype(bool), d["hd"].astype(int)
    val_rows, val_owner, val_truth = d["val_rows"], d["val_owner"], d["val_truth"].astype(int)

    # Load soid_ens6_k100.npz: val_E_f0 is aligned with uval = np.unique(d["val_rows"])
    soid = np.load("setkfl/soid_ens6_k100.npz")
    va_rows = np.unique(val_rows)
    va_E = soid["val_E_f0"].astype(np.float32)  # [len(va_rows), 60]
    print(f"va_rows={va_rows.shape}, va_E={va_E.shape}, edges={soid['edges']}", flush=True)
    # In oppfeat_ens.py: col 0 = c1, col 1 = c1-c2, cols 2..11 = oh (top-1 rank one-hot)
    c1 = va_E[:, 0]
    r1 = va_E[:, 2:12].argmax(1)

    # Map va_rows -> true target rank from d['label'] (group==1)
    y_true = d["label"][va_rows].astype(int)
    hd_va = hd[va_rows]
    blk_va = black[va_rows]

    # Select up to 4000 high-conf matched games (c1 >= edges[1])
    edge_hi = float(soid["edges"][1])
    hi = np.flatnonzero(c1 >= edge_hi)
    print(f"Matched val games (c1>={edge_hi:.3f}): {len(hi)} / {len(va_rows)} ({100*len(hi)/len(va_rows):.1f}%)", flush=True)
    sel = hi[:4000] if len(hi) > 4000 else hi
    wr_b, lead_b = eval_final_positions(m, meta, moves, va_rows[sel], dev=dev, bs=512)

    # Convert Black POV -> Target Player (own) POV
    own_blk = blk_va[sel]
    wr_own = np.where(own_blk[:, None], wr_b, 1.0 - wr_b)
    lead_own = np.where(own_blk[:, None], lead_b, -lead_b)

    delta = y_true[sel] - r1[sel]
    h = hd_va[sel]

    print("\n=== EVEN GAMES (hd == 0): Own Final Winrate & ScoreLead vs (target_rank - opp_rank) ===", flush=True)
    print(f"{'delta':>6} {'n':>6} {'mid_WR':>8} {'fin_WR':>8} {'fin_WR>0.5':>11} {'mid_Lead':>9} {'fin_Lead':>9} {'fin_Lead>0':>11}")
    for dl in [-2, -1, 0, 1, 2]:
        mask = (h == 0) & (delta == dl)
        if mask.sum() < 5:
            continue
        print(f"{dl:>6d} {mask.sum():>6d} {wr_own[mask,0].mean():>8.3f} {wr_own[mask,1].mean():>8.3f} "
              f"{(wr_own[mask,1]>0.5).mean():>11.3f} {lead_own[mask,0].mean():>9.2f} {lead_own[mask,1].mean():>9.2f} "
              f"{(lead_own[mask,1]>0).mean():>11.3f}", flush=True)

    print("\n=== EVEN GAMES (hd == 0, A-3D ranks 2..5 ONLY): Own Final Winrate & ScoreLead vs delta ===", flush=True)
    mid_rank = (y_true[sel] >= 2) & (y_true[sel] <= 5)
    for dl in [-1, 0, 1]:
        mask = (h == 0) & mid_rank & (delta == dl)
        if mask.sum() < 5:
            continue
        print(f"{dl:>6d} {mask.sum():>6d} {wr_own[mask,0].mean():>8.3f} {wr_own[mask,1].mean():>8.3f} "
              f"{(wr_own[mask,1]>0.5).mean():>11.3f} {lead_own[mask,0].mean():>9.2f} {lead_own[mask,1].mean():>9.2f} "
              f"{(lead_own[mask,1]>0).mean():>11.3f}", flush=True)

    print("\n=== HANDICAP GAMES (hd == 1): Own Final Winrate by (own_black, delta) ===", flush=True)
    for ob in [True, False]:
        for dl in [-2, -1, 0, 1, 2]:
            mask = (h == 1) & (own_blk == ob) & (delta == dl)
            if mask.sum() < 5:
                continue
            print(f"own_blk={int(ob)} delta={dl:>+2d} n={mask.sum():>4d} fin_WR={wr_own[mask,1].mean():.3f} fin_Lead={lead_own[mask,1].mean():+.2f}", flush=True)


if __name__ == "__main__":
    main()
