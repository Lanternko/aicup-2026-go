"""Sparse KataGo win-rate / score trajectory per game (runs on the GPU box next to ``katago``).

    python kgtraj.py --data task2_seq.npz --rows rows.npy --out kgt/part --step 10 --chunk 50000

Unlike ``kgfeat`` (every move, but only turns < 180), this evaluates the main net with 1 visit at
turns 0, step, 2*step, ... up to the end of the game plus the final position (after the last
move), so the whole game is covered: who was ahead when, how often the lead swung, whether a
player kept playing a lost game or resigned while far behind. HD<=1 games only (no handicap
stones), Japanese rules, komi 6.5 as in ``kgfeat``.
Output per chunk ``<out>_<k>.npz``: rows, ``turns`` (the grid), ``wr`` / ``lead`` float16
[n, len(turns) + 1] from Black's point of view (last column = final position, NaN past the end),
``n_turns``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

COLS = "ABCDEFGHJKLMNOPQRST"
PASS, PAD = 361, 362


def gtp(tok: int) -> str:
    if tok == PASS:
        return "pass"
    y, x = divmod(int(tok), 19)
    return f"{COLS[x]}{19 - y}"


def run_chunk(a, moves, rows, out):
    grid = np.arange(0, 401, a.step)
    n_turns = (moves != PAD).sum(1)
    G = len(grid)
    wr = np.full((len(rows), G + 1), np.nan, np.float32)
    lead = np.full((len(rows), G + 1), np.nan, np.float32)
    proc = subprocess.Popen([a.katago, "analysis", "-config", a.cfg, "-model", a.model],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(str(out) + ".stderr", "w"),
                            text=True, bufsize=1 << 20)
    queries, remaining, expected = [], {}, 0
    for i in range(len(rows)):
        n = int(n_turns[i])
        if n < 2:
            continue
        turns = sorted(set(int(t) for t in grid if t < n) | {n})
        queries.append({"id": str(i), "moves": [["B" if t % 2 == 0 else "W", gtp(moves[i, t])] for t in range(n)],
                        "rules": "japanese", "komi": 6.5, "boardXSize": 19, "boardYSize": 19, "maxVisits": 1,
                        "analyzeTurns": turns})
        remaining[str(i)] = len(turns)
        expected += len(turns)
    slots = threading.Semaphore(a.inflight)

    def writer():
        for q in queries:
            slots.acquire()
            proc.stdin.write(json.dumps(q) + "\n")
            proc.stdin.flush()

    threading.Thread(target=writer, daemon=True).start()
    t0, got = time.time(), 0
    while got < expected:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("katago exited early")
        r = json.loads(line)
        if "error" in r:
            raise RuntimeError(r)
        if "warning" in r and "turnNumber" not in r:
            continue
        got += 1
        remaining[r["id"]] -= 1
        if remaining[r["id"]] == 0:
            slots.release()
        i, t = int(r["id"]), r["turnNumber"]
        col = G if t == n_turns[i] else t // a.step
        sgn = 1 if t % 2 == 0 else -1  # side to move -> Black's view
        w = r["rootInfo"]["winrate"]
        wr[i, col] = w if sgn == 1 else 1 - w
        lead[i, col] = sgn * r["rootInfo"]["scoreLead"]
        if t == n_turns[i] and t % a.step == 0:  # final position on the grid: fill both
            wr[i, t // a.step], lead[i, t // a.step] = wr[i, col], lead[i, col]
    proc.stdin.close()
    proc.terminate()
    np.savez_compressed(out, rows=rows, turns=grid, wr=wr.astype(np.float16), lead=lead.astype(np.float16),
                        n_turns=n_turns)
    return expected, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True, help="prefix; chunks go to <out>_<k>.npz")
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=50000)
    ap.add_argument("--inflight", type=int, default=256)
    ap.add_argument("--katago", default="./katago")
    ap.add_argument("--cfg", default="kg_analysis.cfg")
    ap.add_argument("--model", default="b18.bin.gz")
    a = ap.parse_args()
    d = np.load(a.data)
    rows = np.load(a.rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(rows), a.chunk):
        out = Path(f"{a.out}_{k // a.chunk}.npz")
        if out.exists():  # resume
            continue
        r = rows[k:k + a.chunk]
        n, sec = run_chunk(a, d["moves"][r], r, out)
        print(f"chunk {k // a.chunk}: {len(r)} games, {n} evals in {sec:.0f}s ({n / sec:.0f}/s); "
              f"{k + len(r)}/{len(rows)} games", flush=True)


if __name__ == "__main__":
    main()
