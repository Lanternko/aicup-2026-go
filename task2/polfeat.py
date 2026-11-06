"""Per-game features from the rank-conditioned move predictor (``rankpolicy.py score`` output).

``moves.npz`` holds, for every position of the scored games, log p(played move | rank) for the
10 ranks. Per game and side (target player / opponent) and phase, the features are the mean of
those log probs and the same minus their mean over ranks (which rank's style fits best).

    python -m task2.polfeat data/runs/p1/moves.npz   # standalone question score on validation
    python polfeat.py dump runs/pf0/moves.npz runs/pf0/feat.npz   # per-game features only
"""
from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np

PHASES = ((0, 40), (40, 100), (100, 1000), (0, 1000))


@lru_cache(maxsize=2)
def _load(path: str):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def _features(z, idx: np.ndarray) -> np.ndarray:
    off = z["offsets"]
    n = off[idx + 1] - off[idx]
    g = np.repeat(np.arange(len(idx)), n)
    src = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx])
    L, t = z["logp"][src].astype(np.float32), z["turn"][src].astype(np.int64)
    own = (t % 2 == 0) == z["black"][idx][g].astype(bool)
    rel = L - L.mean(1, keepdims=True)
    out = []
    for side in (own, ~own):
        for a, b in PHASES:
            m = side & (t >= a) & (t < b)
            cnt = np.bincount(g[m], minlength=len(idx)).astype(np.float32)[:, None]
            for x in (L, rel):
                s = np.zeros((len(idx), 10), np.float32)
                np.add.at(s, g[m], x[m])
                with np.errstate(all="ignore"):
                    out.append(s / cnt)
    return np.concatenate(out, 1)


def features(path: str, rows: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """[len(rows), 2 sides x 4 phases x 20] float32; NaN where a side/phase has no moves."""
    z = _load(path)
    pos = {r: i for i, r in enumerate(z["rows"])}
    idx = np.array([pos[r] for r in rows])
    return np.concatenate([_features(z, idx[i:i + chunk]) for i in range(0, len(idx), chunk)])


def own_loglik(path: str, rows: np.ndarray) -> np.ndarray:
    """Sum over the target player's moves of log p(move | rank): [len(rows), 10]."""
    f = features(path, rows)
    z = _load(path)
    pos = {r: i for i, r in enumerate(z["rows"])}
    idx = np.array([pos[r] for r in rows])
    t0 = z["offsets"][idx]
    n = z["offsets"][idx + 1] - t0
    n_own = np.where(z["black"][idx].astype(bool), (n + 1) // 2, n // 2)
    return np.nan_to_num(f[:, 60:70]) * n_own[:, None]  # own, all-game phase, mean log prob


def dump(path: str, out: str):
    """All scored games' features -> npz (rows, feat); runs standalone on the GPU box."""
    z = _load(path)
    np.savez(out, rows=z["rows"], feat=features(path, z["rows"]))


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2], sys.argv[3])
        sys.exit()
    from . import evalkit as E
    from .baseline import TEMPS, aggregate
    path = sys.argv[1]
    k = np.load("data/task2_probs/kg_val.npz")
    s = np.load("data/seq/task2_seq.npz")
    keep = np.isin(s["val_owner"], k["q"])
    ll = own_loglik(path, s["val_rows"][keep])
    print("per-game acc", round(float((ll.argmax(1) == k["truth"][k["owner"]]).mean()), 3))
    for T in TEMPS + (32, 64, 128):
        r = E.report(E.decide(aggregate(ll, k["owner"], len(k["q"]), T)), k["truth"], k["sizes"])
        print(f"T={T:>3}: " + " ".join(f"{a} {v:.3f}" for a, v in r.items()))
