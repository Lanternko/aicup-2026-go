"""Opponent signal on the clean H1 pool: do a query game's opponent and the candidate's games' opponents look alike?

    python -m task1.oppdev --own runs/v3bdev/emb.npz,runs/v3bdev_s1/emb.npz,runs/v3bdev_own/emb.npz \
        --opp runs/v3bdev_opp/emb.npz runs/v3bdev_ownopp/emb.npz

`--opp` embeddings come from `embed3 --ckpt ... --flip_own` (the row's opponent embedded as if it were the row player).
For each opponent embedding prints (4-fold mean, same folds as task1.embdev):
  alone   question score = mean over query games of the max cosine to the candidate's 10 opponent embeddings
  alone_c same with the candidate's opponent-centroid instead of the max
  fused   t1_08 verifier (own embeddings + --rel rank) + w * log_softmax(S_opp / tau) for a small grid
"""
from __future__ import annotations

import argparse

import numpy as np

from . import eval2 as V
from . import evalkit as E
from . import kgf1
from . import verify2 as T

FOLD_SEEDS = (9100, 9101, 9200, 9201)


def opp_scores(f: E.Fold, opp: T.Emb, mode: str) -> np.ndarray:
    C, Q = V._norm(opp(f.cand)), V._norm(opp(f.query))
    nc, nq = len(f.cand_ids), len(f.question_ids)
    if mode == "centroid":
        Cm = V._norm(V._means(C, f.cand_owner, nc))
        G = Q @ Cm.T
    else:
        S = Q @ C.T  # [query games, cand games]
        G = np.full((len(Q), nc), -9.0)
        np.maximum.at(G.T, f.cand_owner, S.T)  # max over each candidate's games
    out = np.zeros((nq, nc))
    np.add.at(out, f.query_owner, G)
    return out / np.bincount(f.query_owner, minlength=nq)[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", required=True, help="verifier embeddings (comma = concat), e.g. the t1_08 dev trio")
    ap.add_argument("--opp", nargs="+", required=True)
    ap.add_argument("--w", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--tau", type=float, nargs="+", default=[0.02, 0.05])
    a = ap.parse_args()

    kg = kgf1.KG("data/kg1/t1kg_featB.npz")
    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    split = V.get_split(g)
    half_a, _, _ = T.halves(g, split)
    sub = lambda P: g.take(np.flatnonzero(g.meta.player_id.isin(set(P)).to_numpy()))
    model = V.fit_lda(sub(half_a))
    gh = sub(np.load("data/kg1/H1_players.npy", allow_pickle=True))
    evals = [E.build_fold(gh, V.make_split(gh, seed=s, n_folds=1)["folds"][0]) for s in FOLD_SEEDS]
    p0 = set(np.load("data/kg1/t1kgx_part0.npz")["erow"].tolist())
    ev = g.meta[g.meta.player_id.isin(set(split["eval_players"]))]
    frac = ev.erow.isin(p0).groupby(ev.player_id).mean()
    gf = sub(frac[frac == 1].index)
    sims = [E.build_fold(gf, V.make_split(gf, seed=6000 + k, n_folds=1)["folds"][0]) for k in range(16)]

    T.REL, T.REL_GROUPS = True, ("rank",)
    emb = T.Emb(a.own)
    rng = np.random.default_rng(0)
    parts = [T.sample_pairs(T.pair_features(s, model(s.cand), model(s.query), emb, kg), T.labels(s), 60, rng)
             for s in sims]
    clf = T.fit_hgb(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), seed=0)
    logits = [T.game_logits(clf, T.pair_features(f, model(f.cand), model(f.query), emb, kg)) for f in evals]
    base = [V.report(T.question_scores(f, lg, None, 0.1, 0), f) for f, lg in zip(evals, logits)]
    print("verifier (own only)", _agg(base), [round(x["score"], 4) for x in base], flush=True)

    for path in a.opp:
        opp = T.Emb(path)
        for mode in ("max", "centroid"):
            res = [V.report(opp_scores(f, opp, mode), f) for f in evals]
            print(f"{path} alone[{mode}]", _agg(res), flush=True)
        So = [opp_scores(f, opp, "max") for f in evals]
        for tau in a.tau:
            for w in a.w:
                res = [V.report(T.question_scores(f, lg, None, 0.1, 0, S_emb=s, w_emb=w, tau_e=tau), f)
                       for f, lg, s in zip(evals, logits, So)]
                print(f"  fused tau={tau} w={w}", _agg(res), [round(x["score"], 4) for x in res], flush=True)


def _agg(r):
    return {k: round(float(np.mean([x[k] for x in r])), 4) for k in r[0]}


if __name__ == "__main__":
    main()
