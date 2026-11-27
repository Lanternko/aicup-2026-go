"""E-160: Fast batched PyTorch extraction of KataGo b18 value_head (winrate, scoreLead, scoreStdev,
ownership sharpness) at K=8 checkpoints across each game including exact final position (t=n) for all
973,579 games in task2_seq.npz.

Resumable chunked runner (--start_chunk / --end_chunk) so chunks can be split across gpu5090 & gpu5090-3,
then merged with `merge` into `winlead_k8.npz` (~60 MB).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import kgft as KG
from boards import N, PASS, _group, _neigh, njit, prange


@njit(cache=True)
def _kg_one_end(moves, n, keep, board_out, prev_out, ko_out, turn_out):
    """Like kgft._kg_one, but also supports keep[j] == n (exact final position AFTER last move)."""
    board = np.zeros(N * N, np.int8)
    stack = np.empty(N * N, np.int32)
    members = np.empty(N * N, np.int32)
    seen = np.zeros(N * N, np.int64)
    libmark = np.zeros(N * N, np.int64)
    nb = np.empty(4, np.int32)
    nb2 = np.empty(4, np.int32)
    stamp = 0
    ko = -1
    j = 0
    for t in range(n):
        while j < len(keep) and keep[j] == t:
            stamp = KG._encode4(board, board_out[j], stack, seen, members, nb, libmark, stamp)
            for i in range(5):
                prev_out[j, i] = moves[t - 1 - i] if t - 1 - i >= 0 else -1
            ko_out[j] = ko
            turn_out[j] = t
            j += 1
        m = moves[t]
        ko = -1
        if m >= PASS:
            continue
        me = 1 if t % 2 == 0 else 2
        opp = 3 - me
        if board[m] != 0:
            continue
        board[m] = me
        k = _neigh(m, nb2)
        n_cap, cap_at = 0, -1
        for i in range(k):
            r = nb2[i]
            if board[r] == opp:
                stamp += 1
                n_m, n_l = _group(board, r, stack, seen, members, nb, libmark, stamp)
                if n_l == 0:
                    n_cap += n_m
                    cap_at = members[0]
                    for q in range(n_m):
                        board[members[q]] = 0
        if n_cap == 1:
            stamp += 1
            n_m, n_l = _group(board, m, stack, seen, members, nb, libmark, stamp)
            if n_m == 1 and n_l == 1:
                ko = cap_at
    # Exact final position after last move (t == n)
    while j < len(keep) and keep[j] == n:
        stamp = KG._encode4(board, board_out[j], stack, seen, members, nb, libmark, stamp)
        for i in range(5):
            prev_out[j, i] = moves[n - 1 - i] if n - 1 - i >= 0 else -1
        ko_out[j] = ko
        turn_out[j] = n
        j += 1
    return j


@njit(parallel=True, cache=True, nogil=True)
def _kg_all_end(moves, n_turns, keeps, board_out, prev_out, ko_out, turn_out):
    for g in prange(moves.shape[0]):
        _kg_one_end(moves[g], n_turns[g], keeps[g], board_out[g], prev_out[g], ko_out[g], turn_out[g])


FRACS = np.array([0.20, 0.35, 0.50, 0.65, 0.80, 0.90], dtype=np.float32)
K = len(FRACS) + 2  # 6 quantiles + (n-1) + n = 8 positions


def build_keeps(n_turns: np.ndarray) -> np.ndarray:
    G = len(n_turns)
    keeps = np.empty((G, K), np.int32)
    for i, f in enumerate(FRACS):
        keeps[:, i] = np.clip((n_turns * f).astype(np.int32), 0, n_turns)
    keeps[:, -2] = np.maximum(0, n_turns - 1)
    keeps[:, -1] = n_turns
    # Guarantee sorted non-decreasing
    keeps.sort(axis=1)
    return keeps


def run_extract(a):
    dev = "cuda"
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(a.data)
    moves = d["moves"]
    N_tot = len(moves)
    n_chunks = (N_tot + a.chunk - 1) // a.chunk
    c_lo = max(0, a.start_chunk)
    c_hi = min(n_chunks, a.end_chunk if a.end_chunk > 0 else n_chunks)

    # Skip loading model if all requested chunks exist
    todo = [c for c in range(c_lo, c_hi) if not (out_dir / f"chunk_{c:02d}.npz").exists()]
    if not todo:
        print(f"All chunks [{c_lo}, {c_hi}) already done!", flush=True)
        return

    t0 = time.time()
    m = KG.load_kg(a.ckpt, a.kgpy, "cpu").to(dev).eval()
    if a.compile:
        m = torch.compile(m)
    meta = KG.meta_rows(a.kgpy, dev)
    print(f"Loaded KataGo b18 on {dev} (compile={a.compile}) in {time.time()-t0:.1f}s; todo={todo}", flush=True)

    for c in todo:
        t1 = time.time()
        i0 = c * a.chunk
        i1 = min(N_tot, i0 + a.chunk)
        mv = np.ascontiguousarray(moves[i0:i1])
        G = len(mv)
        n_turns = (mv != KG.PAD).sum(1).astype(np.int32)
        keeps = build_keeps(n_turns)
        B_out = np.zeros((G, K, 361), np.uint8)
        P_out = np.full((G, K, 5), -1, np.int16)
        Ko_out = np.full((G, K), -1, np.int16)
        T_out = np.zeros((G, K), np.int16)
        _kg_all_end(mv, n_turns, keeps, B_out, P_out, Ko_out, T_out)
        t_rep = time.time() - t1

        Bf = B_out.reshape(-1, 361)
        Pf = P_out.reshape(-1, 5)
        Kof = Ko_out.reshape(-1)
        Tf = T_out.reshape(-1)
        Ptot = len(Tf)
        wr_b = np.empty(Ptot, np.float32)
        lead_b = np.empty(Ptot, np.float32)
        stdev = np.empty(Ptot, np.float32)
        own_sharp = np.empty(Ptot, np.float32)

        t2 = time.time()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, Ptot, a.bs):
                e = min(Ptot, s + a.bs)
                bt = torch.from_numpy(Bf[s:e]).to(dev, non_blocking=True)
                pt = torch.from_numpy(Pf[s:e]).to(dev, non_blocking=True)
                kot = torch.from_numpy(Kof[s:e]).to(dev, non_blocking=True)
                tt = torch.from_numpy(Tf[s:e]).to(dev, non_blocking=True)
                sp, gl, mt = KG.kg_inputs(bt, pt, kot, tt, meta)
                main = m(sp, gl, input_meta=mt)[0]
                out_val = main[1].float()       # [B, 3]
                out_misc = main[2].float()      # [B, 10]
                out_own = main[4].float()       # [B, 1, 19, 19]
                probs = F.softmax(out_val, dim=1)
                win_stm = probs[:, 0] + 0.5 * probs[:, 2]
                score_stm = out_misc[:, 0] * 20.0
                sd = F.softplus(out_misc[:, 1]) * 20.0
                sharp = torch.tanh(out_own).abs().mean(dim=(1, 2, 3))
                is_b = (tt % 2 == 0)
                wr_b[s:e] = torch.where(is_b, win_stm, 1.0 - win_stm).cpu().numpy()
                lead_b[s:e] = torch.where(is_b, score_stm, -score_stm).cpu().numpy()
                stdev[s:e] = sd.cpu().numpy()
                own_sharp[s:e] = sharp.cpu().numpy()
        t_gpu = time.time() - t2
        tmp = out_dir / f"tmp_{c:02d}.npz"
        dst = out_dir / f"chunk_{c:02d}.npz"
        np.savez(
            tmp, i0=i0, i1=i1,
            wr_b=wr_b.reshape(G, K).astype(np.float16),
            lead_b=lead_b.reshape(G, K).astype(np.float16),
            stdev=stdev.reshape(G, K).astype(np.float16),
            own_sharp=own_sharp.reshape(G, K).astype(np.float16),
            n_turns=n_turns.astype(np.int16),
        )
        os.replace(tmp, dst)
        print(f"chunk {c:02d}/{n_chunks}: rows [{i0}:{i1}] ({G} games) replay={t_rep:.1f}s gpu={t_gpu:.1f}s ({Ptot/t_gpu:.0f} pos/s)", flush=True)


def run_merge(a):
    out_dir = Path(a.out)
    files = sorted(out_dir.glob("chunk_*.npz"))
    assert files, f"no chunks in {out_dir}"
    d = np.load(a.data)
    N_tot = len(d["moves"])
    wr_b = np.empty((N_tot, K), np.float16)
    lead_b = np.empty((N_tot, K), np.float16)
    stdev = np.empty((N_tot, K), np.float16)
    own_sharp = np.empty((N_tot, K), np.float16)
    n_turns = np.empty(N_tot, np.int16)
    seen = np.zeros(N_tot, dtype=bool)
    for f in files:
        z = np.load(f)
        i0, i1 = int(z["i0"]), int(z["i1"])
        wr_b[i0:i1] = z["wr_b"]
        lead_b[i0:i1] = z["lead_b"]
        stdev[i0:i1] = z["stdev"]
        own_sharp[i0:i1] = z["own_sharp"]
        n_turns[i0:i1] = z["n_turns"]
        seen[i0:i1] = True
    assert seen.all(), f"missing {(~seen).sum()} rows!"
    dst = Path(a.merged)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, wr_b=wr_b, lead_b=lead_b, stdev=stdev, own_sharp=own_sharp, n_turns=n_turns)
    os.replace(tmp, dst)
    print(f"Merged {len(files)} chunks -> {dst} ({N_tot} rows, K={K})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "merge"])
    ap.add_argument("--data", default="task2_seq.npz")
    ap.add_argument("--out", default="runs/winlead_k8")
    ap.add_argument("--merged", default="setkfl/winlead_k8.npz")
    ap.add_argument("--ckpt", default="../kgft/b18c384nbt-humanv0.ckpt")
    ap.add_argument("--kgpy", default="../kgft/kg/python")
    ap.add_argument("--chunk", type=int, default=50000)
    ap.add_argument("--start_chunk", type=int, default=0)
    ap.add_argument("--end_chunk", type=int, default=0)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    run_extract(a) if a.cmd == "extract" else run_merge(a)


if __name__ == "__main__":
    main()
