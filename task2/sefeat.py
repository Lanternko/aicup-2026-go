"""Strength Estimator (Chen, Shih & Wu, ICLR 2025) scores for every move of the competition games (GPU box).

    python sefeat.py one  --data task2_seq.npz --ckpt ../se_dl/models/se_go.pt            # sanity: one game
    python sefeat.py score --data task2_seq.npz --ckpt ../se_dl/models/se_go.pt --rows val --out se_val.npz
    (resumable: rerun the same command after a kill or gq pause; finished parts in se_val.npz.parts/ are kept)

The SE net (MiniZero AlphaZero 20b256, TorchScript, frozen) reads MiniZero's 18 Go planes: planes 2i / 2i+1
are the side-to-move / other side's stones i turns back (i = 0..7, zeros before the first move), planes
16 / 17 = black / white to move. Its scalar ``score`` head was trained with a Bradley-Terry ranking loss
over Fox rank groups (3-5k, 1-2k, 1d..9d); higher = stronger. The official evaluator scores the state after
each move, so the score of move t is the net's score on the state after t + 1 moves (the move just played
is visible in the history planes). Output: per game the score and weight of every move, flattened with
offsets (move t of game g at ``off[g] + t``; even t = black's moves).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

try:
    from .boards import N, PAD, PASS, _group, _neigh, njit, prange
except ImportError:
    from boards import N, PAD, PASS, _group, _neigh, njit, prange


@njit(cache=True)
def _replay(moves, n, out):
    """out[k] = board after k + 1 moves (0 empty, 1 black, 2 white), k = 0..n-1."""
    board = np.zeros(N * N, np.int8)
    stack = np.empty(N * N, np.int32)
    members = np.empty(N * N, np.int32)
    seen = np.zeros(N * N, np.int64)
    libmark = np.zeros(N * N, np.int64)
    nb = np.empty(4, np.int32)
    nb2 = np.empty(4, np.int32)
    stamp = 0
    for t in range(n):
        m = moves[t]
        if m < PASS and board[m] == 0:
            me = 1 if t % 2 == 0 else 2
            opp = 3 - me
            board[m] = me
            k = _neigh(m, nb2)
            for i in range(k):
                r = nb2[i]
                if board[r] == opp:
                    stamp += 1
                    n_m, n_l = _group(board, r, stack, seen, members, nb, libmark, stamp)
                    if n_l == 0:
                        for q in range(n_m):
                            board[members[q]] = 0
        for p in range(N * N):
            out[t, p] = board[p]


@njit(parallel=True, cache=True, nogil=True)
def _replay_all(moves, n_turns, off, out):
    for g in prange(moves.shape[0]):
        _replay(moves[g], n_turns[g], out[off[g]:off[g] + n_turns[g]])


def replay(moves):
    """Boards after every move of every game, flattened: [sum n, 361] int8, plus offsets [G + 1]."""
    n_turns = (moves != PAD).sum(1).astype(np.int64)
    off = np.zeros(len(moves) + 1, np.int64)
    off[1:] = np.cumsum(n_turns)
    out = np.zeros((off[-1], N * N), np.int8)
    _replay_all(moves.astype(np.int16), n_turns, off, out)
    return out, off


def features(boards, gidx, t, off, dev):
    """18-plane MiniZero input for the state after move t of game gidx (t, gidx: int64 tensors on dev)."""
    base = off[gidx]
    ks = t[:, None] - torch.arange(8, device=dev)[None]           # history: boards after move t, t-1, ..., t-7
    valid = ks >= 0
    rows = (base[:, None] + ks.clamp(min=0))
    b = boards[rows.reshape(-1)].reshape(len(t), 8, N * N)        # int8 0/1/2
    b = torch.where(valid[..., None], b, torch.zeros_like(b))
    # side to move after move t: white if t even (black just moved), black if t odd
    stm = torch.where(t % 2 == 0, 2, 1).to(torch.int8)[:, None, None]
    other = 3 - stm
    x = torch.empty(len(t), 18, N * N, device=dev, dtype=torch.float32)
    x[:, 0:16:2] = (b == stm).float()
    x[:, 1:16:2] = (b == other).float()
    x[:, 16] = (stm[:, 0] == 1).float()
    x[:, 17] = (stm[:, 0] == 2).float()
    return x.view(len(t), 18, N, N)


def score_rows(m, moves, dev, bs=2048, log=None):
    boards_np, off_np = replay(moves)
    boards = torch.from_numpy(boards_np).to(dev)
    off = torch.from_numpy(off_np).to(dev)
    n = off_np[-1]
    gid = torch.from_numpy(np.repeat(np.arange(len(moves)), np.diff(off_np))).to(dev)
    tt = torch.arange(n, device=dev) - off[gid]
    score = np.zeros(n, np.float32)
    weight = np.zeros(n, np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n, bs):
            x = features(boards, gid[i:i + bs], tt[i:i + bs], off, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(x)
            score[i:i + bs] = o["score"].float().flatten().cpu().numpy()
            weight[i:i + bs] = o["weight"].float().flatten().cpu().numpy()
            if log and (i // bs) % 500 == 0:
                print(f"{i}/{n} {time.time() - t0:.0f}s", flush=True)
    return score, weight, off_np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["one", "score"])
    ap.add_argument("--data", default="task2_seq.npz")
    ap.add_argument("--ckpt", default="../se_dl/models/se_go.pt")
    ap.add_argument("--rows", default="val", help="val | test | train:<n> (random n training games)")
    ap.add_argument("--out", default="se_val.npz")
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--part", type=int, default=2000, help="score: games per resumable part")
    a = ap.parse_args()
    dev = "cuda"
    m = torch.jit.load(a.ckpt, map_location=dev).eval()
    d = np.load(a.data)
    moves, black, label, group = d["moves"], d["black"], d["label"], d["group"]
    if a.cmd == "one":
        tr = np.flatnonzero(group == 0)
        rows = np.random.default_rng(0).choice(tr, 400, replace=False)
        s, w, off = score_rows(m, moves[rows], dev, a.bs)
        own = np.zeros(len(rows)); opp = np.zeros(len(rows))
        for j in range(len(rows)):
            g = s[off[j]:off[j + 1]]
            par = 0 if black[rows[j]] else 1                          # player's moves: even t if black
            own[j] = g[par::2].mean(); opp[j] = g[1 - par::2].mean()
        print("game 0: n moves", off[1], "first scores", np.round(s[:10], 3))
        print("label  mean own-move score  mean opp-move score  (400 random training games)")
        for r in range(10):
            k = label[rows] == r
            print(f"{r}  {own[k].mean():+.4f}  {opp[k].mean():+.4f}  n={k.sum()}")
        print("corr(own, label)", np.corrcoef(own, label[rows])[0, 1], "corr(opp, label)", np.corrcoef(opp, label[rows])[0, 1])
        return
    if a.rows == "val":
        rows = d["val_rows"]
    elif a.rows == "test":
        rows = np.flatnonzero(group == 1)
    else:
        n = int(a.rows.split(":")[1])
        rows = np.sort(np.random.default_rng(0).choice(np.flatnonzero(group == 0), n, replace=False))
    # resumable (gq PAUSE=checkpoint): games are scored in parts of --part games, each written atomically to
    # <out>.parts/; a rerun of the same command skips finished parts. A kill loses at most one part.
    pdir = Path(a.out + ".parts")
    pdir.mkdir(exist_ok=True)
    starts = range(0, len(rows), a.part)
    for i, st in enumerate(starts):
        f = pdir / f"part_{i:04d}.npz"
        if f.exists():
            continue
        s, w, off = score_rows(m, moves[rows[st:st + a.part]], dev, a.bs)
        np.savez(pdir / "tmp.npz", score=s.astype(np.float16), weight=w.astype(np.float16), off=off)
        os.replace(pdir / "tmp.npz", f)
        print(f"part {i + 1}/{len(starts)}: {off[-1]} moves", flush=True)
    P = [np.load(pdir / f"part_{i:04d}.npz") for i in range(len(starts))]
    lens = np.concatenate([np.diff(p["off"]) for p in P])
    off = np.zeros(len(rows) + 1, np.int64)
    off[1:] = np.cumsum(lens)
    np.savez(a.out + ".tmp.npz", rows=rows, score=np.concatenate([p["score"] for p in P]),
             weight=np.concatenate([p["weight"] for p in P]), off=off)
    os.replace(a.out + ".tmp.npz", a.out)
    print("saved", a.out, len(rows), "games", off[-1], "moves")


if __name__ == "__main__":
    main()
