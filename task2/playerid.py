"""Are the Task 2 test players training players? Style retrieval against the training gallery.

Gallery = mean Task 1 style vector (hand features + PCA/LDA, ``task1.baseline``) per (training
player, colour). Three query sets, each matched against the gallery of its colour:
  * positive control: 10 held-out games of 1000 gallery players (those games removed from the gallery);
  * negative control: the validation questions (their players are not in the gallery);
  * the test questions (public + private).
If the test top-1 cosine looks like the positive control, the test players are in the training data
and the matched player's rank is a strong prediction.

    python -m task2.playerid
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from task1.baseline import LDA, Featurizer

from . import evalkit as E


def means(V, keys):
    codes, inv = np.unique(keys, return_inverse=True)
    M = np.zeros((len(codes), V.shape[1]))
    np.add.at(M, inv, V)
    return codes, M / np.bincount(inv)[:, None]


def main():
    g = E.load_train()
    split = E.get_split(g)
    meta = g.meta.reset_index(drop=True)
    val = meta.player_id.isin(set(split["val_players"])).to_numpy()
    key = (meta.player_id + "|" + meta.color).to_numpy()
    rng = np.random.default_rng(0)

    # positive control: 1000 (player, colour) keys with >= 30 games, 10 of them held out
    tr = np.flatnonzero(~val)
    cnt = pd.Series(key[tr]).value_counts()
    pos_keys = rng.choice(cnt.index[cnt >= 30].to_numpy(), 1000, replace=False)
    held = []
    for k, rows in pd.Series(tr).groupby(key[tr]):
        if k in set(pos_keys):
            held.append(rng.choice(rows.to_numpy(), 10, replace=False))
    held = np.concatenate(held)
    gal = np.setdiff1d(tr, held)

    feat = Featurizer().fit(g.take(gal))
    pc = pd.Series(meta.player_id.to_numpy()[gal]).value_counts()
    fit_rows = gal[pd.Series(meta.player_id.to_numpy()[gal]).map(pc).to_numpy() >= 10]
    fit_rows = rng.choice(fit_rows, min(len(fit_rows), 300_000), replace=False)
    lda = LDA().fit(feat(g.take(fit_rows)), key[fit_rows])
    emb = lambda gg: lda(feat(gg))  # noqa: E731

    Vg = np.concatenate([emb(g.take(gal[i:i + 100_000])) for i in range(0, len(gal), 100_000)])
    gk, G = means(Vg, key[gal])
    gn = pd.Series(key[gal]).value_counts().reindex(gk).to_numpy()
    ok = gn >= 5
    gk, G = gk[ok], G[ok]
    gcol = np.array([k.rsplit("|", 1)[1] for k in gk])
    center = {c: G[gcol == c].mean(0) for c in ("B", "W")}  # colour is the dominant LDA direction
    G = G - np.stack([center[c] for c in gcol])
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    print(f"gallery {len(gk)} (player, colour) keys")
    grank = meta.drop_duplicates("player_id").set_index("player_id")["rank"]
    gr = np.array([E.RANK_IDX[grank[k.rsplit("|", 1)[0]]] for k in gk])

    def match(V, owner, colours):
        _, Q = means(V, owner)
        Q = Q - np.stack([center[c] for c in colours])
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        S = Q @ G.T
        S[colours[:, None] != gcol[None]] = -9
        top = S.argmax(1)
        srt = np.sort(S, 1)
        return top, srt[:, -1], srt[:, -1] - srt[:, -2]

    out = {}
    # positive
    Vh = emb(g.take(held))
    hk = key[held]
    top, s1, gap = match(Vh, hk, np.array([k.rsplit("|", 1)[1] for k in np.unique(hk)]))
    truth_k = np.unique(hk)
    out["pos"] = (s1, gap)
    pr = np.array([E.RANK_IDX[grank[k.rsplit("|", 1)[0]]] for k in truth_k])
    print(f"positive: top-1 player acc {np.mean(gk[top] == truth_k):.3f}, matched rank exact "
          f"{np.mean(gr[top] == pr):.3f}, score {E.score(gr[top], pr).mean():.3f}")
    # negative: validation questions
    qs = split["questions"]
    rows, owner = E.question_rows(g, qs)
    top, s1, gap = match(emb(g.take(rows)), owner, np.array([q["color"] for q in qs]))
    truth = np.array([E.RANK_IDX[q["rank"]] for q in qs])
    out["neg"] = (s1, gap)
    print(f"negative (val): matched-player rank exact {np.mean(gr[top] == truth):.3f}, "
          f"score {E.score(gr[top], truth).mean():.3f}")
    # test
    for sp in ("public", "private"):
        tg, qids, tow = E.load_test(sp)
        cols = tg.meta.groupby(tow).color.first().to_numpy()
        top, s1, gap = match(emb(tg), tow, cols)
        out[sp] = (s1, gap)
        np.savez(f"data/task2_probs/playerid_{sp}.npz", top=gk[top], rank=gr[top], s1=s1, gap=gap, qids=np.array(qids))
    for k, (s1, gap) in out.items():
        print(f"{k:8s} top1 cos q10/50/90 {np.percentile(s1, [10, 50, 90]).round(3)}  "
              f"gap q10/50/90 {np.percentile(gap, [10, 50, 90]).round(3)}")


if __name__ == "__main__":
    main()
