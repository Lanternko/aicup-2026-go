"""Per-game features from the sparse KataGo trajectory (``kgtraj.py`` output copied to ``data/kgt/``).

    python -m task2.trajfeat   # -> data/set/trajfeat.npz (rows, feat, names, side)

The win rate / score lead every 10 moves plus the final position, turned to the target player's
point of view: how the game ended (final lead -- a short game with a big margin is a resignation,
a long game played out while hopelessly behind is not), how volatile it was (lead changes, how
often a near-won position was lost, how far the evaluation jumps between checkpoints), and how long
each side kept playing a lost position. ``side``: 0 shared, 1 target player, 2 opponent.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np

KGT = "data/kgt/p_*.npz"
SEQ = Path("data/seq/task2_seq.npz")
OUT = Path("data/set/trajfeat.npz")
PHASES = ((0, 60), (60, 150), (150, 1000))


def load():
    zs = [np.load(f) for f in sorted(glob.glob(KGT))]
    return (np.concatenate([z["rows"] for z in zs]), zs[0]["turns"],
            np.concatenate([z["wr"] for z in zs]).astype(np.float32),
            np.concatenate([z["lead"] for z in zs]).astype(np.float32),
            np.concatenate([z["n_turns"] for z in zs]))


def features(turns, wr, lead, n_turns, black):
    s = np.where(black.astype(bool), 1.0, -1.0)[:, None]
    w = np.where(s > 0, wr, 1 - wr)  # target player's win rate
    L = lead * s
    fw, fl = w[:, -1], L[:, -1]  # final position
    g, gl = w[:, :-1], L[:, :-1]  # grid
    valid = ~np.isnan(g)
    dw, dl = np.diff(g, axis=1), np.diff(gl, axis=1)
    t = turns[1:]
    F, names, side = [], [], []

    def add(v, nm, sd):
        F.append(v.astype(np.float32)), names.append(nm), side.append(sd)

    def nmean(x, m):
        m = m & ~np.isnan(x)
        c = m.sum(1)
        with np.errstate(all="ignore"):
            return np.where(c > 0, np.where(m, x, 0).sum(1) / c, np.nan)

    def nmax(x, m):
        x = np.where(m & ~np.isnan(x), x, -np.inf).max(1)
        return np.where(np.isinf(x), np.nan, x)

    add(fw, "final_wr", 0), add(np.clip(fl, -80, 80), "final_lead", 0), add(np.clip(np.abs(fl), 0, 80), "final_abs", 0)
    add(((fw > 0.95) | (fw < 0.05)).astype(float), "final_decided", 0)
    # final margin per remaining length: big margin + short game = resignation
    add(np.clip(np.abs(fl), 0, 80) / np.maximum(n_turns, 1) * 100, "abs_per_100", 0)
    m_all = valid[:, 1:] & valid[:, :-1]
    cross = (np.sign(g[:, 1:] - 0.5) != np.sign(g[:, :-1] - 0.5)) & m_all
    add(cross.sum(1), "wr_crossings", 0)
    add(nmean(np.abs(dw), m_all), "wr_absdelta", 0)
    add(nmean(np.clip(np.abs(dl), 0, 40), m_all), "lead_absdelta", 0)
    for a, b in PHASES:
        m = m_all & (t[None] >= a) & (t[None] < b)
        add(nmean(np.clip(np.abs(dl), 0, 40), m), f"lead_absdelta_{a}_{b}", 0)
        add(nmax(np.abs(dl), m), f"lead_maxjump_{a}_{b}", 0)
    mid = valid & (g > 0.1) & (g < 0.9)
    add(mid.sum(1) / np.maximum(valid.sum(1), 1), "frac_open", 0)
    for sd, ws, ls, nm in ((1, g, gl, "own"), (2, 1 - g, -gl, "opp")):
        won = np.where(valid, ws >= 0.9, False)
        lost_after = np.zeros(len(g), bool)
        # reached >= 0.9 at some checkpoint and later fell below 0.5 (blown win), incl. the final position
        first = np.where(won.any(1), won.argmax(1), g.shape[1])
        fin = fw if sd == 1 else 1 - fw
        later_min = np.array([np.nanmin(np.r_[ws[i, first[i]:], fin[i]]) if first[i] < g.shape[1] else np.nan
                              for i in range(len(g))])
        add(np.where(np.isnan(later_min), np.nan, later_min < 0.5), f"{nm}_blown", sd)
        add(won.sum(1), f"{nm}_won_pts", sd)
        hopeless = valid & (ws < 0.03)
        add(hopeless.sum(1), f"{nm}_hopeless_pts", sd)  # checkpoints played on while lost (x10 moves)
        # first hopeless checkpoint -> moves played after it
        fh = np.where(hopeless.any(1), turns[hopeless.argmax(1)], np.nan)
        add(np.where(np.isnan(fh), np.nan, n_turns - fh), f"{nm}_moves_after_lost", sd)
        dws = np.diff(ws, axis=1)
        add(nmax(-dws, m_all), f"{nm}_maxdrop", sd)
        add(nmean(np.clip(-np.diff(ls, axis=1), 0, 40), m_all), f"{nm}_mean_leadloss", sd)
        add(nmax(-np.diff(ls, axis=1), m_all & (t[None] >= 150)), f"{nm}_maxleadloss_150", sd)
    return np.stack(F, 1), names, np.array(side)


def main():
    rows, turns, wr, lead, nt = load()
    seq = np.load(SEQ)
    feat, names, side = features(turns, wr, lead, nt, seq["black"][rows])
    np.savez(OUT, rows=rows, feat=feat.astype(np.float16), names=np.array(names), side=side)
    print(f"wrote {OUT}: {feat.shape}")
    lab, grp = seq["label"][rows], seq["group"][rows]
    m0 = grp <= 1
    for j, nm in enumerate(names):
        v = feat[:, j]
        print(f"{nm:>24}: " + " ".join(f"{np.nanmean(v[m0 & (lab == r)]):7.3f}" for r in range(10)))


if __name__ == "__main__":
    main()
