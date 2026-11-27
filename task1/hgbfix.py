"""Fable consult 8 action 1: verifier HGB fixes on the candloo pools, t1_13 recipe (emb = trio, emb2 = seqagg).

    python -m task1.hgbfix --emb2 runs/seqagg_avg4/emb.npz

(a) n_iter_ of the current fit (early_stopping 'auto' is on: >10k rows, 10% row-random validation, and the
    61 pairs of a query game land on both sides of it)
(b) average of 5 HGBs (negatives re-drawn with rng k, HGB seed k)
(c) early_stopping=False, max_iter 300 / 500 / 1000, picked on held-out sims (train sims 0-11, pick on 12-15),
    never on H1
(d) one more column: the query game's own-move count (short games -> less reliable embeddings)
Every variant is scored on H1 / H1-7 / pub / priv with paired deltas vs the t1_13 recipe (a single 'auto' HGB).
Acceptance (consult 8): H1+pub+priv combined >= +0.004 and no pool below -0.003.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import eval2 as V
from . import evalkit as E
from . import kgf1
from . import verify2 as T
from .candloo import TRIO, loo_fold, per_question, summary
from .probedev import FOLD_SEEDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trio", default=TRIO)
    ap.add_argument("--emb2", default="runs/seqagg_avg4/emb.npz")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_avg", type=int, default=5)
    ap.add_argument("--iters", type=int, nargs="+", default=[300, 500, 1000])
    ap.add_argument("--only", nargs="+", default=None, help="run only these variants (skips held-out selection "
                    "unless a noES variant is asked for)")
    ap.add_argument("--save_S", default="", help="E-133: save question score matrices per variant/pool/fold here")
    a = ap.parse_args()
    t0 = time.time()
    lap = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)

    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    split = V.get_split(g)
    half_a, _, _ = T.halves(g, split)
    sub = lambda P: g.take(np.flatnonzero(g.meta.player_id.isin(set(P)).to_numpy()))
    gh = sub(np.load("data/kg1/H1_players.npy", allow_pickle=True))
    own, e2 = T.Emb(a.trio), T.Emb(a.emb2)
    gh7 = gh.take(np.flatnonzero(np.isin(gh.meta.erow.to_numpy(), np.intersect1d(own.rows, e2.rows))))
    pools = {"H1": [E.build_fold(gh, V.make_split(gh, seed=s, n_folds=1)["folds"][0]) for s in FOLD_SEEDS],
             "H1-7": [loo_fold(gh7, 500 + k) for k in range(a.seeds)]}
    for sp in ("public", "private"):
        pools[sp[:4]] = [loo_fold(T.test_fold2(sp).cand, 700 + k) for k in range(a.seeds)]

    kg = kgf1.KG("data/kg1/t1kg_featB.npz")
    model = V.fit_lda(sub(half_a))
    p0 = set(np.load("data/kg1/t1kgx_part0.npz")["erow"].tolist())
    ev = g.meta[g.meta.player_id.isin(set(split["eval_players"]))]
    frac = ev.erow.isin(p0).groupby(ev.player_id).mean()
    gf = sub(frac[frac == 1].index)
    sims = [E.build_fold(gf, V.make_split(gf, seed=6000 + k, n_folds=1)["folds"][0]) for k in range(16)]
    T.REL, T.REL_GROUPS = True, ("rank",)
    i_own = __import__("common.features", fromlist=["SCALAR_NAMES"]).SCALAR_NAMES.index("n_own")

    def feats(f):
        X = T.pair_features(f, model(f.cand), model(f.query), own, kg, e2)
        q = np.broadcast_to(f.query.scal[:, i_own][:, None, None], X.shape[:2] + (1,)).astype(np.float32)
        return np.concatenate([X, q], -1)  # last column = (d), dropped for the other variants

    Xs = [feats(s) for s in sims]
    ys = [T.labels(s) for s in sims]
    lap("sim features")
    Xp = {k: [feats(f) for f in fs] for k, fs in pools.items()}
    lap("pool features")

    def fit(idx, rng_seed, seed, qlen, **kw):
        rng = np.random.default_rng(rng_seed)
        parts = [T.sample_pairs(Xs[i] if qlen else Xs[i][..., :-1], ys[i], 60, rng) for i in idx]
        return T.fit_hgb(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), seed=seed, **kw)

    def logit(clf, X, qlen):
        return T.game_logits(clf, X if qlen else X[..., :-1])

    # ---- (c) pick early stopping / max_iter on held-out sims, never on H1
    print("\n== held-out sims (train 0-11, score 12-15)")
    best = {}
    for qlen in (() if a.only else (False, True)):
        res = {}
        for name, kw in [("auto", {})] + [(f"noES{m}", dict(early_stopping=False, max_iter=m)) for m in a.iters]:
            clf = fit(range(12), 0, 0, qlen, **kw)
            s = np.concatenate([per_question(T.question_scores(sims[i], logit(clf, Xs[i], qlen), None, 0.1, 0), sims[i])
                                for i in range(12, 16)])
            res[name] = s.mean()
            lap(f"  qlen={qlen} {name:8s} n_iter_={clf.n_iter_:4d} held-out {s.mean():.4f}")
        best[qlen] = max((k for k in res if k != "auto"), key=res.get)
        print(f"  -> qlen={qlen}: best noES = {best[qlen]}")

    kw_of = lambda name: {} if name == "auto" else dict(early_stopping=False, max_iter=int(name[4:]))
    if a.only:
        best = {False: "noES1000", True: "noES1000"}  # E-130 held-out pick
    variants = {"base": ("auto", False, 1), f"avg{a.n_avg}": ("auto", False, a.n_avg),
                f"{best[False]}": (best[False], False, 1), f"{best[False]}_avg{a.n_avg}": (best[False], False, a.n_avg),
                "qlen": ("auto", True, 1), f"qlen_{best[True]}_avg{a.n_avg}": (best[True], True, a.n_avg)}
    cache = {}  # (config, qlen, k) -> fitted HGB on all 16 sims
    out = {}
    if a.only:
        variants = {k: v for k, v in variants.items() if k in a.only}
    for vname, (cfg, qlen, n) in variants.items():
        lg = None
        for k in range(n):
            key = (cfg, qlen, k)
            if key not in cache:
                cache[key] = fit(range(16), k, k, qlen, **kw_of(cfg))
                lap(f"  fit {key} n_iter_={cache[key].n_iter_}")
            L = {p: [logit(cache[key], X, qlen) for X in Xs_] for p, Xs_ in Xp.items()}
            lg = L if lg is None else {p: [x + y for x, y in zip(lg[p], L[p])] for p in L}
        Sq = {p: [T.question_scores(f, l / n, None, 0.1, 0) for f, l in zip(pools[p], lg[p])] for p in pools}
        if a.save_S:
            Path(a.save_S).mkdir(parents=True, exist_ok=True)
            for p in pools:
                for k, (f, S_) in enumerate(zip(pools[p], Sq[p])):
                    np.savez(Path(a.save_S) / f"{vname}_{p}_{k}.npz", S=S_, truth=f.truth, sizes=f.sizes)
        out[vname] = {p: np.concatenate([per_question(S_, f) for f, S_ in zip(pools[p], Sq[p])]) for p in pools}
        print(f"\n== {vname}: " + "  ".join(f"{p} {s.mean():.4f}" for p, s in out[vname].items()), flush=True)
        if vname != "base":
            ds = {p: out[vname][p] - out["base"][p] for p in pools}
            comb = np.mean([ds[p].mean() for p in ("H1", "publ", "priv")])
            print("   vs base " + "  ".join(f"{p} {d.mean():+.4f}+-{d.std() / np.sqrt(len(d)):.4f}" for p, d in ds.items())
                  + f"  | H1+pub+priv {comb:+.4f}", flush=True)
        for p in pools:
            sz = np.concatenate([f.sizes for f in pools[p]])
            print(f"   {p:5s} {summary(out[vname][p], sz)}")
    lap("done")


if __name__ == "__main__":
    main()
