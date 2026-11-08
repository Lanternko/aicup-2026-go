"""Sample board positions for the Task 2 board model (runs on the GPU box; numpy + numba).

    python boards.py --data task2_seq.npz --out boards_k16 --K 16

Replays every game of ``task2_seq.npz`` (tokens y*19+x, 361 pass, 362 pad; black moves first,
colours alternate; HD<=1 games have no setup stones) and keeps K positions per game, chosen at
random among the target player's turns (seeded per game). For each kept turn t:
  * ``board`` uint8 [361]: the position before move t; 0 empty, 1..3 black stone whose group has
    1 / 2 / 3+ liberties, 5..7 the same for white;
  * ``move`` int16: the move played at t (0..360, 361 pass); ``prev1`` / ``prev2``: the moves at
    t-1 / t-2 (-1 if none); ``turn`` int16: t.
Output ``<out>_{board,move,prev1,prev2,turn}.npy`` with shape [N, K, ...], aligned with the rows
of ``task2_seq.npz``. Without numba the same code runs in plain Python (slow; for checking).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pure-Python fallback
    def njit(*a, **k):
        return (lambda f: f) if not a or not callable(a[0]) else a[0]
    prange = range

N, PASS, PAD = 19, 361, 362


@njit(cache=True)
def _neigh(p, out):
    y, x = divmod(p, N)
    k = 0
    if y > 0:
        out[k] = p - N
        k += 1
    if y < N - 1:
        out[k] = p + N
        k += 1
    if x > 0:
        out[k] = p - 1
        k += 1
    if x < N - 1:
        out[k] = p + 1
        k += 1
    return k


@njit(cache=True)
def _group(board, p, stack, seen, members, nb, libmark, stamp):
    """Flood-fill the group at p. Returns (n_members, n_liberties); members[:n] are its points."""
    c = board[p]
    n_m, n_l, top = 0, 0, 0
    stack[0] = p
    top = 1
    seen[p] = stamp
    while top > 0:
        top -= 1
        q = stack[top]
        members[n_m] = q
        n_m += 1
        k = _neigh(q, nb)
        for i in range(k):
            r = nb[i]
            if board[r] == 0:
                if libmark[r] != stamp:
                    libmark[r] = stamp
                    n_l += 1
            elif board[r] == c and seen[r] != stamp:
                seen[r] = stamp
                stack[top] = r
                top += 1
    return n_m, n_l


@njit(cache=True)
def _encode(board, out, stack, seen, members, nb, libmark, stamp):
    """board (0 empty, 1 black, 2 white) -> out with liberty classes. Returns the next stamp."""
    for p in range(N * N):
        out[p] = 0
    for p in range(N * N):
        if board[p] != 0 and out[p] == 0:
            stamp += 1
            n_m, n_l = _group(board, p, stack, seen, members, nb, libmark, stamp)
            v = (0 if board[p] == 1 else 4) + min(n_l, 3)
            for i in range(n_m):
                out[members[i]] = v
    return stamp


@njit(cache=True)
def _replay_one(moves, n, keep, board_out, move_out, p1_out, p2_out, turn_out):
    board = np.zeros(N * N, np.int8)
    stack = np.empty(N * N, np.int32)
    members = np.empty(N * N, np.int32)
    seen = np.zeros(N * N, np.int64)
    libmark = np.zeros(N * N, np.int64)
    nb = np.empty(4, np.int32)
    nb2 = np.empty(4, np.int32)
    stamp = 0
    j = 0
    for t in range(n):
        if j < len(keep) and keep[j] == t:
            stamp = _encode(board, board_out[j], stack, seen, members, nb, libmark, stamp)
            move_out[j] = moves[t]
            p1_out[j] = moves[t - 1] if t >= 1 else -1
            p2_out[j] = moves[t - 2] if t >= 2 else -1
            turn_out[j] = t
            j += 1
        m = moves[t]
        if m >= PASS:
            continue
        me = 1 if t % 2 == 0 else 2
        opp = 3 - me
        if board[m] != 0:  # occupied (bad record): skip the move
            continue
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
    return j


@njit(parallel=True, cache=True, nogil=True)
def _replay_all(moves, n_turns, keeps, board_out, move_out, p1_out, p2_out, turn_out):
    for g in prange(moves.shape[0]):
        _replay_one(moves[g], n_turns[g], keeps[g], board_out[g], move_out[g], p1_out[g], p2_out[g],
                    turn_out[g])


def choose_turns(n_turns: np.ndarray, black: np.ndarray, K: int, seed: int = 0, side: str = "own") -> np.ndarray:
    """K sorted turns per game among the target player's turns (side "own"), the opponent's ("opp")
    or both ("all"), with repeats if too few."""
    rng = np.random.default_rng(seed)
    out = np.empty((len(n_turns), K), np.int32)
    for g in range(len(n_turns)):
        if side == "all":
            own = np.arange(n_turns[g])
        else:
            own = np.arange(0 if bool(black[g]) == (side == "own") else 1, n_turns[g], 2)
        own = own[own < n_turns[g]]
        pick = rng.choice(own, K, replace=len(own) < K)
        out[g] = np.sort(pick)
    return out


def build(moves, black, K, seed=0, side="own"):
    n_turns = (moves != PAD).sum(1).astype(np.int32)
    return build_keeps(moves, choose_turns(n_turns, black, K, seed, side))


def build_keeps(moves, keeps):
    """Positions at the given sorted turns per game (keeps [G, K]; turns past the end stay empty)."""
    n_turns = (moves != PAD).sum(1).astype(np.int32)
    keeps = np.ascontiguousarray(keeps, np.int32)
    G, K = keeps.shape
    board = np.zeros((G, K, N * N), np.uint8)
    mv, p1, p2, tn = (np.zeros((G, K), np.int16) for _ in range(4))
    _replay_all(moves.astype(np.int16), n_turns, keeps, board, mv, p1, p2, tn)
    return board, mv, p1, p2, tn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = np.load(a.data)
    t0 = time.time()
    arrs = build(d["moves"], d["black"], a.K, a.seed)
    for name, x in zip(("board", "move", "prev1", "prev2", "turn"), arrs):
        np.save(f"{a.out}_{name}.npy", x)
    print(f"{len(d['moves'])} games x {a.K} positions in {time.time() - t0:.0f}s -> {a.out}_*.npy", flush=True)


if __name__ == "__main__":
    main()
