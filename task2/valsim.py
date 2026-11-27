"""Validation with the opponent fingerprint simulated at a test-like training-opponent share (val_f40 / val_f60).

    python -m task2.valsim ens30 ens40 [--keep 1,0.75,0.5] [--reps 3] [--w 0.3]

Why: about 80% of the validation questions' opponents are training players, against ~60% (public) and
~40% (private) in the test questions (E-056). Opponent IDs are not in the SGFs, so questions cannot be
filtered by "opponent is a training player". What can be simulated is the fingerprint layer: build the
fingerprint index (opponent's first K own moves == exactly one training player's opening) from only a
random ``keep`` share of the non-validation training players, so the effective share becomes ~0.8*keep
(keep 0.75 -> val_f60, keep 0.5 -> val_f40). The match->rank table is cross-fitted over two halves of the
validation players (opptest2.py fits it in-sample, which is optimistic too).

Not simulated: the move models' opponent heads have still seen ~80% of the validation opponents in
training. That part needs a retrain without those players.

Inputs: data/task2_probs/<name>_val.npz (logp before the fingerprint), as used by opptest2.py.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np
import pandas as pd

from . import evalkit as E

FD = Path("data/features/opp")
KS = (10, 8, 6, 5, 4)
OC = [f"open{i}" for i in range(10)]
RI = {r: i for i, r in enumerate(E.RANKS)}


def load():
    own = pd.concat([pd.read_parquet(Path("data/features") / f"train_{r}.parquet",
                                     columns=["player_id", "game_id", "color", "rank", "hd"] + OC) for r in E.RANKS],
                    ignore_index=True)
    opp = pd.concat([pd.read_parquet(FD / f"train_{r}.parquet", columns=["player_id", "game_id", "color"] + OC)
                     for r in E.RANKS], ignore_index=True)
    assert (own.game_id.values == opp.game_id.values).all()
    split = E.get_split(E.load_train())
    qs = split["questions"]
    val = set(split["val_players"])
    truth = np.array([RI[q["rank"]] for q in qs])
    s = np.load("data/seq/task2_seq.npz")
    assert (s["val_truth"] == truth).all(), "validation question order mismatch"
    key = pd.Series(np.arange(len(opp)), index=pd.MultiIndex.from_frame(opp[["player_id", "game_id"]]))
    rows = key.loc[[(q["player_id"], x) for q in qs for x in q["games"]]].to_numpy()
    owner = np.repeat(np.arange(len(qs)), [q["n"] for q in qs])
    players = np.array([q["player_id"] for q in qs])
    nq = np.array([q["n"] for q in qs])
    return own, opp, val, truth, rows, owner, players, nq


class Fingerprint:
    def __init__(self, own, val):
        self.O = own[OC].to_numpy()
        self.col = own.color.to_numpy()
        self.pid = own.player_id.to_numpy()
        self.ok = (~own.player_id.isin(val).to_numpy()) & (own.hd.to_numpy() <= 1)
        self.prank = dict(zip(own.player_id, own["rank"].map(RI)))
        self.train_players = np.unique(self.pid[self.ok])

    def index(self, keep_players):
        mask = self.ok & np.isin(self.pid, keep_players)
        idx = {K: collections.defaultdict(set) for K in KS}
        O, col, pid = self.O, self.col, self.pid
        for i in np.flatnonzero(mask):
            for K in KS:
                if O[i, K - 1] >= 0:
                    idx[K][(col[i], O[i, :K].tobytes())].add(pid[i])
        return idx

    def matches(self, idx, O, col):
        lev = np.full(len(O), -1)
        mr = np.full(len(O), -1)
        for j, (o, c) in enumerate(zip(O, col)):
            for li, K in enumerate(KS):
                if o[K - 1] < 0:
                    continue
                m = idx[K].get((c, o[:K].tobytes()))
                if m and len(m) <= 1:
                    lev[j] = li
                    mr[j] = self.prank[next(iter(m))]
                    break
        return lev, mr


def adjust(lev, mr, owner, truth, half, nq_total):
    """Cross-fitted fingerprint log-likelihood-ratio per question: table from one half of the players, applied to the other."""
    A = np.zeros((nq_total, 10))
    gq = owner
    for h in (0, 1):
        fit = (half[gq] != h) & (lev >= 0)
        T = np.ones((len(KS), 10, 10))
        np.add.at(T, (lev[fit], mr[fit], truth[gq][fit]), 1)
        T = np.log(T / T.sum(2, keepdims=True) * 10)
        app = (half[gq] == h) & (lev >= 0)
        np.add.at(A, gq[app], T[lev[app], mr[app]])
    return A


def score(L, truth):
    return E.score(E.decide(np.exp(L)), truth)


def boot_se(d, players, n_boot=2000, seed=0):
    up, inv = np.unique(players, return_inverse=True)
    pd_ = np.bincount(inv, weights=d, minlength=len(up))
    pn = np.bincount(inv, minlength=len(up))
    idx = np.random.default_rng(seed).integers(0, len(up), (n_boot, len(up)))
    return (pd_[idx].sum(1) / pn[idx].sum(1)).std()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="data/task2_probs/<name>_val.npz, logp before the fingerprint")
    ap.add_argument("--keep", default="1,0.75,0.5", help="share of non-val training players kept in the index")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--w", type=float, default=0.3, help="fingerprint weight (opptest2 uses 0.3)")
    ap.add_argument("--out", default="data/results/valsim.npz")
    a = ap.parse_args()
    own, opp, val, truth, rows, owner, players, nq = load()
    fp = Fingerprint(own, val)
    Oq, cq = opp[OC].to_numpy()[rows], opp.color.to_numpy()[rows]
    up = np.unique(players)
    half = dict(zip(up, np.random.default_rng(123).permutation(len(up)) % 2))
    half = np.array([half[p] for p in players])
    Ls = {n: np.load(f"data/task2_probs/{n}_val.npz")["logp"] for n in a.names}
    for n, L in Ls.items():
        assert L.shape == (len(truth), 10), (n, L.shape)
    keeps = [float(x) for x in a.keep.split(",")]
    res = {}  # (keep, name) -> per-question score averaged over reps
    print(f"players in index pool {len(fp.train_players)}; val questions {len(truth)}")
    for n in a.names:
        res[(0.0, n)] = score(Ls[n], truth)
    for k in keeps:
        reps = 1 if k >= 1 else a.reps
        acc = {n: np.zeros(len(truth)) for n in a.names}
        hit = []
        for r in range(reps):
            rng = np.random.default_rng(1000 + r)
            kp = fp.train_players if k >= 1 else rng.choice(fp.train_players, int(round(k * len(fp.train_players))),
                                                             replace=False)
            lev, mr = fp.matches(fp.index(kp), Oq, cq)
            hit.append((lev >= 0).mean())
            A = adjust(lev, mr, owner, truth, half, len(truth))
            for n in a.names:
                acc[n] += score(Ls[n] + a.w * A, truth) / reps
        for n in a.names:
            res[(k, n)] = acc[n]
        print(f"keep {k:.2f} (f~{0.8 * k:.2f}): games matched {np.mean(hit):.3f}")
    print()
    hdr = f"{'setting':14s}" + "".join(f"{n:>12s}" for n in a.names)
    print(hdr)
    for k in [0.0] + keeps:
        lab = "no fingerprint" if k == 0 else f"f~{0.8 * k:.2f}"
        print(f"{lab:14s}" + "".join(f"{res[(k, n)].mean():12.4f}" for n in a.names))
    if len(a.names) >= 2:
        base = a.names[0]
        print(f"\npaired differences vs {base} (SE: player bootstrap); by games per question N=5/10/15/20")
        for n in a.names[1:]:
            for k in [0.0] + keeps:
                d = res[(k, n)] - res[(k, base)]
                lab = "no fingerprint" if k == 0 else f"f~{0.8 * k:.2f}"
                byn = " ".join(f"{d[nq == m].mean():+.4f}" for m in (5, 10, 15, 20))
                print(f"{n:>10s} {lab:14s} {d.mean():+.4f} ± {boot_se(d, players):.4f}   N: {byn}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, names=np.array(a.names), keeps=np.array([0.0] + keeps),
             scores=np.array([[res[(k, n)] for n in a.names] for k in [0.0] + keeps]), truth=truth, players=players)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
