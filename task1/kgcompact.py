"""Per-move KataGo rank log-probs packed per game for the Task 1 embedding (GPU box; numpy only).

    python kgcompact.py t1kgA_part0.npz runs/t1kgA0 kgseq_A0.npz

``kgft.py score`` (``--score_k 0``) leaves ``<run>/moves_{own,opp}.npz``: every position of every
game of the part file, in game then turn order. Here each game becomes float16 [SEQ, 10]: at the
row player's own moves the own-side heads (log p of the move under ranks 1..10), at the opponent's
moves the opponent heads (still indexed by the row player's rank); 0 at padding. Output:
``erow`` (task1v2_seq.npz rows) and ``kg``.
"""
import sys

import numpy as np

SEQ = 256


def main(part, run, out):
    p = np.load(part)
    zo, zp = np.load(f"{run}/moves_own.npz"), np.load(f"{run}/moves_opp.npz")
    rows, off, turn = zo["rows"], zo["offsets"], zo["turn"].astype(np.int64)
    assert (rows == np.arange(len(p["erow"]))).all() and (zp["offsets"] == off).all()
    n = len(rows)
    g = np.repeat(np.arange(n), np.diff(off))
    own = (turn % 2 == 0) == p["black"][g].astype(bool)
    keep = turn < SEQ
    L = np.where(own[:, None], zo["logp"], zp["logp"])
    kg = np.zeros((n, SEQ, 10), np.float16)
    kg[g[keep], turn[keep]] = L[keep]
    np.savez(out, erow=p["erow"], kg=kg)
    print("wrote", out, kg.shape, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
