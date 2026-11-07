"""Per-move KataGo features for Task 2 (runs on the GPU box next to ``katago``; numpy only).

    python kgfeat.py --data task2_seq.npz --rows rows.npy --out kg/part0.npz [--max_turns 200]

For each game (rows of ``task2_seq.npz``; tokens y*19+x, 361 pass) the KataGo analysis engine is
queried with 1 visit per position:
  * main net, every turn t < T: policy prob of the move actually played, whether it is the
    policy top-1, root winrate / scoreLead (side to move);
  * human-SL net (``-human-model``) at each profile in ``PROFILES``, target player's turns only:
    log prob of the actual move.
Output (aligned with --rows): ``feat`` float16 [n, T, 4 + K] with columns
[main_logp, main_top1, winrate, scoreLead, human_logp(profile_k)...] (NaN where not analysed),
``n_turns`` [n]. Rules: Japanese, komi 6.5 (HD<=1 games only).

``--human_only --profiles rank_1d,rank_3d`` skips the main-net queries (already analysed) and writes
only the human-SL columns for those profiles: ``feat`` [n, T, K].

``--visits 32 --t0 20 --profiles ""`` searches each main-net position with that many visits (turns
t0 <= t < T only, NaN elsewhere) and skips the human-SL queries: ``feat`` [n, T, 4].
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

PROFILES = ["rank_15k", "rank_8k", "rank_4k", "rank_1k", "rank_2d", "rank_5d"]
COLS = "ABCDEFGHJKLMNOPQRST"
PASS, PAD = 361, 362
EPS = 1e-6


def gtp(tok: int) -> str:
    if tok == PASS:
        return "pass"
    y, x = divmod(int(tok), 19)
    return f"{COLS[x]}{19 - y}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_turns", type=int, default=180)
    ap.add_argument("--inflight", type=int, default=64, help="max queries sent but not finished")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--katago", default="./katago")
    ap.add_argument("--cfg", default="kg_analysis.cfg")
    ap.add_argument("--model", default="b18.bin.gz")
    ap.add_argument("--human", default="human.bin.gz")
    ap.add_argument("--profiles", default=",".join(PROFILES), help="comma-separated humanSLProfile names")
    ap.add_argument("--human_only", action="store_true", help="skip the main-net queries")
    ap.add_argument("--visits", type=int, default=1, help="main-net search visits per position")
    ap.add_argument("--t0", type=int, default=0, help="first main-net turn analysed")
    a = ap.parse_args()
    profiles = [p for p in a.profiles.split(",") if p]
    off = 0 if a.human_only else 4
    d = np.load(a.data)
    rows = np.load(a.rows)
    moves, black = d["moves"][rows], d["black"][rows]
    T, K = a.max_turns, len(profiles)
    n_turns = np.minimum((moves != PAD).sum(1), T)
    feat = np.full((len(rows), T, off + K), np.nan, np.float32)

    proc = subprocess.Popen([a.katago, "analysis", "-config", a.cfg, "-model", a.model, "-human-model", a.human],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(a.out + ".stderr", "w"),
                            text=True, bufsize=1 << 20)
    expected = 0
    queries, remaining = [], {}
    for i in range(len(rows)):
        n = int(n_turns[i])
        if n < 2:
            continue
        mv = [["B" if t % 2 == 0 else "W", gtp(moves[i, t])] for t in range(n)]
        base = {"moves": mv, "rules": "japanese", "komi": 6.5, "boardXSize": 19, "boardYSize": 19,
                "maxVisits": 1, "includePolicy": True}
        turns = list(range(min(a.t0, n - 1), n))
        if not a.human_only:
            queries.append({**base, "id": f"{i}|m", "analyzeTurns": turns, "maxVisits": a.visits})
            remaining[f"{i}|m"] = len(turns)
            expected += len(turns)
        own = [t for t in range(n) if (t % 2 == 0) == bool(black[i])]
        for k, p in enumerate(profiles):
            queries.append({**base, "id": f"{i}|{k}", "analyzeTurns": own,
                            "overrideSettings": {"humanSLProfile": p}})
            remaining[f"{i}|{k}"] = len(own)
            expected += len(own)
    slots = threading.Semaphore(a.inflight)  # KataGo queues every turn of every query in memory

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
        i, kind = r["id"].split("|")
        i, t = int(i), r["turnNumber"]
        mv = int(moves[i, t])
        if kind == "m":
            pol = r["policy"]
            feat[i, t, 0] = np.log(max(pol[mv], EPS))
            feat[i, t, 1] = float(int(np.argmax(pol)) == mv)
            feat[i, t, 2] = r["rootInfo"]["winrate"]
            feat[i, t, 3] = r["rootInfo"]["scoreLead"]
        else:
            feat[i, t, off + int(kind)] = np.log(max(r["humanPolicy"][mv], EPS))
        if got % 50000 == 0 or (a.verbose and got % 2000 == 0):
            el = time.time() - t0
            print(f"{got}/{expected} evals, {got / el:.0f}/s, eta {(expected - got) / (got / el) / 60:.1f} min", flush=True)
    proc.stdin.close()
    proc.terminate()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, rows=rows, feat=feat.astype(np.float16), n_turns=n_turns)
    print(f"wrote {a.out}: {len(rows)} games, {expected} evals in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
