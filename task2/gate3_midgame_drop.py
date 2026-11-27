"""Gate Test 3: Measure whether consecutive 32-move midgame scoreLead drops (Delta_lead_t, t=50..81)
from KataGo b18 separate adjacent ranks (especially A/1D/2D/3D) on UNMATCHED games!
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F

import kgft as KG
from winlead_extract import _kg_all_end


def main():
    dev = "cuda"
    t0 = time.time()
    m = KG.load_kg("../kgft/b18c384nbt-humanv0.ckpt", "../kgft/kg/python", "cpu").to(dev).eval()
    meta = KG.meta_rows("../kgft/kg/python", dev)
    d = np.load("task2_seq.npz")
    moves, black, label = d["moves"], d["black"].astype(bool), d["label"].astype(int)
    uval = np.unique(d["val_rows"])
    # Pick 1500 games with n_turns >= 90 balanced across all 10 ranks (150/rank)
    nt_u = (moves[uval] != KG.PAD).sum(1)
    rng = np.random.default_rng(7)
    sel = []
    for r in range(10):
        cand = uval[(label[uval] == r) & (nt_u >= 90)]
        sel.append(rng.choice(cand, min(150, len(cand)), replace=False))
    rows = np.concatenate(sel)
    G = len(rows)
    mv = np.ascontiguousarray(moves[rows])
    nt = (mv != KG.PAD).sum(1).astype(np.int32)
    K = 33  # turns 50..82 => 32 consecutive move transitions!
    keeps = np.broadcast_to(np.arange(50, 50 + K, dtype=np.int32)[None, :], (G, K)).copy()
    B_out = np.zeros((G, K, 361), np.uint8)
    P_out = np.full((G, K, 5), -1, np.int16)
    Ko_out = np.full((G, K), -1, np.int16)
    T_out = np.zeros((G, K), np.int16)
    _kg_all_end(mv, nt, keeps, B_out, P_out, Ko_out, T_out)

    Bf, Pf, Kof, Tf = B_out.reshape(-1, 361), P_out.reshape(-1, 5), Ko_out.reshape(-1), T_out.reshape(-1)
    Ptot = len(Tf)
    lead_b = np.empty(Ptot, np.float32)
    t1 = time.time()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, Ptot, 256):
            e = min(Ptot, s + 256)
            sp, gl, mt = KG.kg_inputs(
                torch.from_numpy(Bf[s:e]).to(dev),
                torch.from_numpy(Pf[s:e]).to(dev),
                torch.from_numpy(Kof[s:e]).to(dev),
                torch.from_numpy(Tf[s:e]).to(dev), meta
            )
            main = m(sp, gl, input_meta=mt)[0]
            score_stm = main[2][:, 0].float() * 20.0
            is_b = (torch.from_numpy(Tf[s:e]).to(dev) % 2 == 0)
            lead_b[s:e] = torch.where(is_b, score_stm, -score_stm).cpu().numpy()
    t_gpu = time.time() - t1
    print(f"Eval {Ptot} pos ({G} games x {K}) in {t_gpu:.1f}s ({Ptot/t_gpu:.0f} pos/s)", flush=True)

    L = lead_b.reshape(G, K)
    # Turn t -> t+1: if t even, Black played move t -> Black's drop = max(0, L[:, t] - L[:, t+1])
    #                if t odd,  White played move t -> White's drop = max(0, L[:, t+1] - L[:, t])
    dL = L[:, 1:] - L[:, :-1]  # [G, 32]
    b_drops = np.maximum(0.0, -dL[:, 0::2])  # turns 50,52,...,80 (16 Black moves)
    w_drops = np.maximum(0.0, +dL[:, 1::2])  # turns 51,53,...,81 (16 White moves)
    ob = black[rows]
    own_d = np.where(ob[:, None], b_drops, w_drops)
    opp_d = np.where(ob[:, None], w_drops, b_drops)

    y = label[rows]
    print(f"\n{'rank':>4} {'n':>4} {'own_mean':>9} {'own_med':>8} {'own_p90':>8} {'drop>3':>7} {'drop>7':>7} {'opp_mean':>9}")
    for r in range(10):
        mr = y == r
        print(f"{r:>4d} {mr.sum():>4d} {own_d[mr].mean():>9.3f} {np.median(own_d[mr]):>8.3f} "
              f"{np.quantile(own_d[mr], 0.90):>8.3f} {(own_d[mr]>3).mean():>7.3f} {(own_d[mr]>7).mean():>7.3f} {opp_d[mr].mean():>9.3f}")


if __name__ == "__main__":
    main()
