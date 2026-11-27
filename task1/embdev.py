"""Task 1 A/B on the held-out clean half-B pool H1 (data/kg1/H1_players.npy: 823 kfl0-scored players that no
dev embedding trained on; see memory/lessons.md L-004).

    python -m task1.embdev runs/v3aB/emb.npz runs/v3bdev/emb.npz            # one config per embedding
    python -m task1.embdev runs/v3bdev/emb.npz runs/v3bdev/emb.npz,runs/v3bdev_s1/emb.npz   # concat ensemble
    python -m task1.embdev runs/v3bdev/emb.npz --rel 0 1 --hgb_seeds 1 5    # verifier feature / seed grid

Verifier = t1_05 recipe (16 sims of the 709 kfl0-only eval players, KataGo features) -> 4 folds of H1
(seeds 9100, 9101, 9200, 9201). Prints the 4-fold mean (with '@n' per number of query games) and per fold.
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np

from . import eval2 as V
from . import evalkit as E
from . import kgf1
from . import verify2 as T

FOLD_SEEDS = (9100, 9101, 9200, 9201)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("embs", nargs="+", help="emb.npz paths; comma-joined = concatenated ensemble")
    ap.add_argument("--rel", type=int, nargs="+", default=[0], help="verify2.REL values to try")
    ap.add_argument("--groups", nargs="+", default=["rank,same,question,scal"],
                    help="with --rel 1: comma-joined verify2.REL_GROUPS subsets to try")
    ap.add_argument("--hgb_seeds", type=int, nargs="+", default=[1], help="numbers of HGB seeds to average")
    ap.add_argument("--alone", action="store_true", help="also score the embedding alone")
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

    cfgs = [(r, gr) for r in a.rel for gr in (a.groups if r else [""])]
    for path, (rel, groups) in itertools.product(a.embs, cfgs):
        T.REL, T.REL_GROUPS = bool(rel), tuple(groups.split(","))
        emb = T.Emb(path)
        rng = np.random.default_rng(0)
        parts = [T.sample_pairs(T.pair_features(s, model(s.cand), model(s.query), emb, kg), T.labels(s), 60, rng)
                 for s in sims]
        X, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        clfs = [T.fit_hgb(X, y, seed=k) for k in range(max(a.hgb_seeds))]
        Xe = [T.pair_features(f, model(f.cand), model(f.query), emb, kg) for f in evals]
        for ns in a.hgb_seeds:
            res = []
            for f, Xf in zip(evals, Xe):
                logit = np.mean([T.game_logits(c, Xf) for c in clfs[:ns]], 0)
                S = T.question_scores(f, logit, None, 0.1, 0)
                res.append(V.report(S, f))  # '@n' = score on questions with n query games
            print(f"{path} rel={rel}:{groups} hgb_seeds={ns} n_feat={X.shape[1]}\n  ", _agg(res),
                  [round(x["score"], 4) for x in res], flush=True)
        if a.alone:
            res = [V.report(T.emb_scores(f, emb), f) for f in evals]
            print("  alone", _agg(res), [round(x["score"], 4) for x in res], flush=True)


def _agg(r):
    return {k: round(float(np.mean([x[k] for x in r])), 4) for k in r[0]}


if __name__ == "__main__":
    main()
