"""Feasibility of reverse opponent search (E-143): does a question's target player show up as the *opponent* in
training games, and can the question's own-side embedding find those games?

    python revfeas.py --run runs/oppid_g          # on the GPU box, CPU only (numpy)

Uses what oppid.py predict already wrote: valq_own (validation-question games, own side), tr_opp (60k training
games, opponent side), valx_own (other games of validation players, own side = known positives for an unseen
player) and test_own. Query = mean own-side embedding of a question. The cosine scale of a true match comes from
valx_own (same player, a game outside the question); the false-match rate from valx_own games of other players.
For tr_opp games above a threshold the owner's rank is compared with the question's target rank.
"""
import argparse
from pathlib import Path

import numpy as np


def nrm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def qmean(emb, owner, nq):
    Q = np.zeros((nq, emb.shape[1]), np.float32)
    np.add.at(Q, owner, emb)
    return nrm(Q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/oppid_g")
    ap.add_argument("--data", default="task2_seq.npz")
    ap.add_argument("--players", default="task2_player.npy")
    a = ap.parse_args()
    run = Path(a.run)
    s = np.load(a.data)
    label, group = s["label"], s["group"]
    vrows, vowner, truth, towner = s["val_rows"], s["val_owner"], s["val_truth"], s["test_owner"]
    pl = np.load(a.players)

    def load(name):
        z = np.load(run / f"pred_{name}.npz")
        return z["rows"], nrm(z["emb"].astype(np.float32))

    r, e = load("valq_own")
    pos = np.full(len(label), -1)
    pos[r] = np.arange(len(r))
    Q = qmean(e[pos[vrows]], vowner, len(truth))
    qpl = np.zeros(len(truth), np.int64)
    qpl[vowner] = pl[vrows]
    xr, xe = load("valx_own")
    S = Q @ xe.T
    same = qpl[:, None] == pl[xr][None, :]
    ps, ns = S[same], S[~same]
    print(f"valx_own: {len(xr)} games; positives {same.sum()} (question, other game of the same player)")
    print("  cos of positives: quantiles 10/25/50/75/90 " + " ".join(f"{q:.3f}" for q in np.quantile(ps, [.1, .25, .5, .75, .9])))
    nsub = np.random.default_rng(0).choice(ns, 5_000_000)
    tr, te = load("tr_opp")
    T = Q @ te.T
    print(f"tr_opp: {len(tr)} training games (opponent side), {len(tr) / (group == 0).sum():.3f} of all training games")
    d = np.abs(label[tr][None, :] - truth[:, None])
    print("  thr   recall(pos)  FPR(neg)   tr_opp pairs  expected false  est. true  per question (x full set)"
          "  |owner rank - target|<=1 above thr")
    scale = (group == 0).sum() / len(tr)
    for th in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        rec, fpr = (ps >= th).mean(), (nsub >= th).mean()
        m = T >= th
        n, ef = m.sum(), fpr * T.size
        print(f"  {th:.2f}  {rec:8.3f}    {fpr:.2e}  {n:9d}   {ef:11.0f}   {n - ef:9.0f}   {(n - ef) * scale / len(truth) / max(rec, 1e-6):8.2f}"
              f"          {d[m].mean() if 0 else (d[m] <= 1).mean():.3f}")
    print(f"  base rate |owner rank - target|<=1 over all pairs: {(d <= 1).mean():.3f}")
    # question-level: best tr_opp match per question
    best = T.max(1)
    print("  best match per question (60k sample): quantiles 50/75/90/99 " + " ".join(f"{q:.3f}" for q in np.quantile(best, [.5, .75, .9, .99])))
    # same analysis on the test questions (public = group 2, private = group 3)
    r, e = load("test_own")
    for g, nm in ((2, "public"), (3, "private")):
        mk = group[r] == g
        Qt = qmean(e[mk], towner[r[mk]], towner[r[mk]].max() + 1)
        Tt = Qt @ te.T
        line = f"  test {nm}: {len(Qt)} questions; pairs above thr / expected false:"
        for th in (0.40, 0.45, 0.50, 0.55):
            line += f"  {th:.2f}: {(Tt >= th).sum()}/{(nsub >= th).mean() * Tt.size:.0f}"
        print(line)
    line = f"  val (same thr, scaled to 400 questions):"
    for th in (0.40, 0.45, 0.50, 0.55):
        line += f"  {th:.2f}: {(T >= th).sum() * 400 / len(truth):.0f}/{(nsub >= th).mean() * T.size * 400 / len(truth):.0f}"
    print(line)


if __name__ == "__main__":
    main()
