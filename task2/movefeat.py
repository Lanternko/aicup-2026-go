"""Move-geometry features per game for the set model (no engine needed).

    python -m task2.movefeat   # -> data/set/movefeat.npz (rows, feat, names, side)

Style beyond move quality: how far a player's move is from the opponent's previous move (local
answer vs tenuki), from their own previous move, how often they play on the 1st/2nd line, by game
phase, for the target player and the opponent separately; plus game length. Higher ranks finish
earlier (resignation) and tenuki more. ``side``: 0 shared, 1 target player, 2 opponent -- the
set model routes each block to its stream.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SEQ = Path("data/seq/task2_seq.npz")
SET = Path("data/set/set_pol.npz")
OUT = Path("data/set/movefeat.npz")
PHASES = ((0, 60), (60, 150), (150, 1000))
PAD = 362


def features(moves: np.ndarray, black: np.ndarray):
    M = moves.astype(np.int64)
    n = (M != PAD).sum(1)
    on = M < 361
    x, y = M % 19, M // 19
    line = np.minimum(np.minimum(x, 18 - x), np.minimum(y, 18 - y))  # 0 = first line
    T = M.shape[1]
    t = np.arange(T)
    d1 = np.full(M.shape, np.nan)  # distance to the previous move (the opponent's)
    d2 = np.full(M.shape, np.nan)  # distance to the mover's own previous move
    ok1 = on[:, 1:] & on[:, :-1]
    d1[:, 1:] = np.where(ok1, np.hypot(x[:, 1:] - x[:, :-1], y[:, 1:] - y[:, :-1]), np.nan)
    ok2 = on[:, 2:] & on[:, :-2]
    d2[:, 2:] = np.where(ok2, np.hypot(x[:, 2:] - x[:, :-2], y[:, 2:] - y[:, :-2]), np.nan)
    own = (t[None] % 2 == 0) == black[:, None].astype(bool)
    feats, names = [n.astype(np.float32), (n < 150).astype(np.float32)], ["len", "short"]
    sides = [0, 0]

    def mean(v, m):
        m = m & ~np.isnan(v)
        c = m.sum(1)
        with np.errstate(all="ignore"):
            return np.where(c > 0, np.where(m, v, 0).sum(1) / c, np.nan)

    def flag(b, d):  # 0/1, NaN where the distance is undefined
        return np.where(np.isnan(d), np.nan, b.astype(float))

    for si, (sn, sm) in enumerate((("own", own), ("opp", ~own))):
        for a, b in PHASES:
            m = sm & (t[None] >= a) & (t[None] < b) & on
            for nm, v in (("dprev", d1), ("dself", d2), ("tenuki", flag(d1 > 6, d1)), ("local", flag(d1 <= 2, d1)),
                          ("line1", (line == 0).astype(float)), ("line2", (line == 1).astype(float)),
                          ("far", flag(d2 > 8, d2))):
                feats.append(mean(v, m))
                names.append(f"{sn}_{nm}_{a}_{b}")
                sides.append(si + 1)
    return np.stack(feats, 1).astype(np.float32), names, np.array(sides)


def main():
    seq = np.load(SEQ)
    z = np.load(SET)
    rows = np.unique(np.concatenate([z["tr_rows"], np.unique(seq["val_rows"]), z["te_rows"]]))
    out = []
    for i in range(0, len(rows), 50000):
        r = rows[i:i + 50000]
        f, names, sides = features(seq["moves"][r], seq["black"][r])
        out.append(f)
    feat = np.concatenate(out)
    np.savez(OUT, rows=rows, feat=feat.astype(np.float16), names=np.array(names), side=sides)
    print(f"wrote {OUT}: {feat.shape}")
    lab = seq["label"][rows]
    for j, nm in enumerate(names):
        v = feat[:, j]
        g = [np.nanmean(v[(lab == r) & (seq["group"][rows] == 0)]) for r in range(10)]
        print(f"{nm:>22}: " + " ".join(f"{x:.3f}" for x in g))


if __name__ == "__main__":
    main()
