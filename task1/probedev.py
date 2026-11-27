"""Frozen KataGo trunk probe on the clean H1 pool (Fable consult 5, diagnostic 1).

    python -m task1.probedev data/kg1/probe_trunk_pca.npz [--own runs/v3bdev/emb.npz,...]

``task1/trunkprobe.py`` features (PCA-256 of 3 phase means of trunk vectors) -> LDA fitted on the
half-A sample in the same file (1000 players x 40 games, disjoint from H1) -> H1 4 folds (task1.embdev seeds):
  alone   probe-LDA cosine, question mean (V.scores "mean")
  ens     concatenated with the own embeddings, embedding-only score
  fused   t1_08 verifier + w * log_softmax(S_probe / tau)
Gate (Fable): alone >= 0.35 or fused >= +0.015 over the verifier.
"""
from __future__ import annotations

import argparse

import numpy as np

from . import eval2 as V
from . import evalkit as E
from . import kgf1
from . import verify2 as T
from .baseline import LDA

FOLD_SEEDS = (9100, 9101, 9200, 9201)


class ArrEmb(T.Emb):
    def __init__(self, rows, emb):
        o = np.argsort(rows)
        self.rows, self.emb = rows[o], (emb / np.linalg.norm(emb, axis=1, keepdims=True))[o].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--own", default="runs/v3bdev/emb.npz,runs/v3bdev_s1/emb.npz,runs/v3bdev_own/emb.npz")
    ap.add_argument("--n_pca", type=int, nargs="+", default=[128, 256])
    ap.add_argument("--n_out", type=int, default=128)
    ap.add_argument("--w", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--tau", type=float, nargs="+", default=[0.05, 0.1])
    ap.add_argument("--raw", action="store_true", help="probe file is an embedding (rows, emb): no PCA/LDA")
    a = ap.parse_args()

    z = np.load(a.probe)
    prow, X = z["rows"], (z["emb"].astype(np.float32) if a.raw else z["pca"])
    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    split = V.get_split(g)
    half_a, _, _ = T.halves(g, split)
    sub = lambda P: g.take(np.flatnonzero(g.meta.player_id.isin(set(P)).to_numpy()))
    gh = sub(np.load("data/kg1/H1_players.npy", allow_pickle=True))
    evals = [E.build_fold(gh, V.make_split(gh, seed=s, n_folds=1)["folds"][0]) for s in FOLD_SEEDS]
    if not a.raw:
        pid = g.meta.player_id.to_numpy()[prow]
        tr = np.isin(pid, list(set(half_a)))
        print(f"probe rows {len(prow)}; LDA train {tr.sum()} games / {len(set(pid[tr]))} players", flush=True)

    # verifier (t1_08 recipe) logits on the H1 folds
    kg = kgf1.KG("data/kg1/t1kg_featB.npz")
    model = V.fit_lda(sub(half_a))
    p0 = set(np.load("data/kg1/t1kgx_part0.npz")["erow"].tolist())
    ev = g.meta[g.meta.player_id.isin(set(split["eval_players"]))]
    frac = ev.erow.isin(p0).groupby(ev.player_id).mean()
    gf = sub(frac[frac == 1].index)
    sims = [E.build_fold(gf, V.make_split(gf, seed=6000 + k, n_folds=1)["folds"][0]) for k in range(16)]
    T.REL, T.REL_GROUPS = True, ("rank",)
    own = T.Emb(a.own)
    rng = np.random.default_rng(0)
    parts = [T.sample_pairs(T.pair_features(s, model(s.cand), model(s.query), own, kg), T.labels(s), 60, rng)
             for s in sims]
    clf = T.fit_hgb(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), seed=0)
    logits = [T.game_logits(clf, T.pair_features(f, model(f.cand), model(f.query), own, kg)) for f in evals]
    base = [V.report(T.question_scores(f, lg, None, 0.1, 0), f) for f, lg in zip(evals, logits)]
    print("verifier", _agg(base), [round(x["score"], 4) for x in base], flush=True)
    res = [V.report(T.emb_scores(f, own), f) for f in evals]
    print("own emb alone", _agg(res), flush=True)

    for npca in ([0] if a.raw else a.n_pca):
        pe = ArrEmb(prow, X if a.raw else LDA(npca, a.n_out).fit(X[tr], pid[tr])(X))
        res = [V.report(T.emb_scores(f, pe), f) for f in evals]
        print(f"probe n_pca={npca} alone", _agg(res), [round(x["score"], 4) for x in res], flush=True)
        r = np.intersect1d(own.rows, prow)
        eo = own.emb[np.searchsorted(own.rows, r)]
        ep = pe.emb[np.searchsorted(pe.rows, r)]
        eo = eo / np.linalg.norm(eo, axis=1, keepdims=True)
        both = ArrEmb(r, np.concatenate([eo, ep], 1))  # equal weight: cos = mean of the two cosines
        res = [V.report(T.emb_scores(f, both), f) for f in evals]
        print(f"  own+probe emb-only", _agg(res), flush=True)
        Sp = [T.emb_scores(f, pe) for f in evals]
        for tau in a.tau:
            for w in a.w:
                res = [V.report(T.question_scores(f, lg, None, 0.1, 0, S_emb=s, w_emb=w, tau_e=tau), f)
                       for f, lg, s in zip(evals, logits, Sp)]
                print(f"  fused tau={tau} w={w}", _agg(res), [round(x["score"], 4) for x in res], flush=True)


def _agg(r):
    return {k: round(float(np.mean([x[k] for x in r])), 4) for k in r[0]}


if __name__ == "__main__":
    main()
