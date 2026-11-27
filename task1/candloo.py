"""Candidate leave-out estimate + WCCN/LDA back-end for the fused kgid term (Fable consult 6, sections 1 and 3.4).

    python -m task1.candloo --kgid runs/kgid0/emb.npz [--seeds 3] [--n_out 256 128 64]

Pools use fixed seeds, so two runs with different --kgid are comparable pool by pool (E-120: kgid0 numbers).

Pools, all scored with the t1_10 recipe (HGB verifier on 16 sims of the kfl0-scored eval players, Emb = trio +
kgid concatenated, plus w * log_softmax(S_kgid / tau) at question level):
  H1      the usual 4 H1 folds (10 candidate games, 1/2/3/5 query games) -- the reference number
  H1-7    H1 players rebuilt like the leave-out pools: 600 players x 7 candidate games, 400 distinct targets
          with 1/2/3 query games from their remaining games
  pub/priv  the real test candidates (600 x 10 games per split, each split its own pool, R-002), rebuilt the same
          way; the test's own query games are not used
H1-7 vs pub/priv is the population shift between our dev players and the test candidates. L-001 type: only for
estimating and choosing w / tau / back-end, nothing is trained on the test candidates. Dev embeddings only
(v3bdev trio, kgid0/1 trained with H1 excluded): none of them saw the test candidates.

Back-end (``--n_out``): baseline.LDA fitted on group 1 (eval players) kgid embeddings, applied to the kgid
S_emb only (not the HGB: the sims come from group 1). n_out = n_pca = 256 is plain WCCN (within-player
whitening); smaller n_out also drops the least discriminative directions.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from . import eval2 as V
from . import evalkit as E
from . import kgf1
from . import verify2 as T
from .baseline import LDA
from .probedev import FOLD_SEEDS, ArrEmb

TRIO = "runs/v3bdev/emb.npz,runs/v3bdev_s1/emb.npz,runs/v3bdev_own/emb.npz"
SEQ = "data/seq/task1v2_seq.npz"


def loo_fold(g: E.Games, seed: int, n_cand=7, sizes=(1, 2, 3), pool=600, n_q=400) -> E.Fold:
    """Pool of `pool` players x n_cand games; n_q distinct targets get 1/2/3 of their other games as a question."""
    rng = np.random.default_rng(seed)
    by = g.meta.groupby("player_id").indices
    players = np.array(sorted(p for p, ix in by.items() if len(ix) >= n_cand + max(sizes)))
    if len(players) > pool:
        players = np.sort(rng.choice(players, pool, replace=False))
    targets = rng.choice(len(players), min(n_q, len(players)), replace=False)
    qsize = dict(zip(targets.tolist(), rng.permutation(np.resize(np.array(sizes), len(targets))).tolist()))
    ci, co, qi, qo, truth, szs = [], [], [], [], [], []
    for i, p in enumerate(players):
        ix = rng.permutation(by[p])
        ci += ix[:n_cand].tolist()
        co += [i] * n_cand
        if i in qsize:
            n = qsize[i]
            qi += ix[n_cand:n_cand + n].tolist()
            qo += [len(truth)] * n
            truth.append(i)
            szs.append(n)
    return E.Fold(g.take(np.array(ci)), np.array(co), list(players), g.take(np.array(qi)), np.array(qo),
                  [f"q{k:04d}" for k in range(len(truth))], np.array(truth), np.array(szs))


def per_question(S, f):
    return E.score_top5(E.top5(S), f.truth)


def summary(s, sizes):
    out = {"score": round(float(s.mean()), 4)}
    for n in np.unique(sizes):
        out[f"@{n}"] = round(float(s[sizes == n].mean()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kgid", default="runs/kgid0/emb.npz")
    ap.add_argument("--trio", default=TRIO)
    ap.add_argument("--seeds", type=int, default=3, help="leave-out draws per pool")
    ap.add_argument("--w", type=float, nargs="+", default=[0.5, 1.0, 1.5])
    ap.add_argument("--tau", type=float, nargs="+", default=[0.05])
    ap.add_argument("--emb2", action="store_true", help="consult 7: verifier gets trio as emb and --kgid as its own block")
    ap.add_argument("--emb3", default="", help="second backbone embedding as its own verifier block")
    ap.add_argument("--per_n", action="store_true", help="fusion weight x number of query games")
    ap.add_argument("--jos", action="store_true", help="E-141: add the corner joseki block to the verifier")
    ap.add_argument("--save", default="", help="save per-question 'verifier only' scores per pool (paired comparisons)")
    ap.add_argument("--n_out", type=int, nargs="*", default=[], help="LDA back-end dims, e.g. 256 128 64 (256 = WCCN); closed in E-120")
    a = ap.parse_args()
    t0 = time.time()

    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    split = V.get_split(g)
    half_a, _, _ = T.halves(g, split)
    sub = lambda P: g.take(np.flatnonzero(g.meta.player_id.isin(set(P)).to_numpy()))
    gh = sub(np.load("data/kg1/H1_players.npy", allow_pickle=True))

    own = T.Emb(a.trio) if a.emb2 else T.Emb(f"{a.trio},{a.kgid}")
    e2 = T.Emb(a.kgid) if a.emb2 else None
    # kgid emb.npz only covers the H1 games used by the 4 standard folds: rebuild H1-7 from those
    gh7 = gh.take(np.flatnonzero(np.isin(gh.meta.erow.to_numpy(), np.intersect1d(own.rows, e2.rows) if e2 else own.rows)))
    print(f"H1-7 source: {len(gh7.meta)} embedded games / {gh7.meta.player_id.nunique()} players", flush=True)
    pools = {"H1": [E.build_fold(gh, V.make_split(gh, seed=s, n_folds=1)["folds"][0]) for s in FOLD_SEEDS],
             "H1-7": [loo_fold(gh7, 500 + k) for k in range(a.seeds)]}
    for sp in ("public", "private"):
        c = T.test_fold2(sp).cand
        assert (c.meta.groupby("player_id").size() == 10).all()
        pools[sp[:4]] = [loo_fold(c, 700 + k) for k in range(a.seeds)]
    for k, fs in pools.items():
        print(f"{k}: {len(fs)} folds, {len(fs[0].cand_ids)} candidates, {len(fs[0].truth)} questions", flush=True)

    # verifier, t1_10 recipe (probedev config B)
    kg = kgf1.KG("data/kg1/t1kg_featB.npz")
    model = V.fit_lda(sub(half_a))
    p0 = set(np.load("data/kg1/t1kgx_part0.npz")["erow"].tolist())
    ev = g.meta[g.meta.player_id.isin(set(split["eval_players"]))]
    frac = ev.erow.isin(p0).groupby(ev.player_id).mean()
    gf = sub(frac[frac == 1].index)
    sims = [E.build_fold(gf, V.make_split(gf, seed=6000 + k, n_folds=1)["folds"][0]) for k in range(16)]
    T.REL, T.REL_GROUPS = True, ("rank",)
    if a.emb3:
        T.EMB3 = T.Emb(a.emb3)
    if a.jos:
        from .joseki import Jos
        T.JOS = Jos()
    rng = np.random.default_rng(0)
    parts = [T.sample_pairs(T.pair_features(s, model(s.cand), model(s.query), own, kg, e2), T.labels(s), 60, rng)
             for s in sims]
    clf = T.fit_hgb(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), seed=0)
    logits = {k: [T.game_logits(clf, T.pair_features(f, model(f.cand), model(f.query), own, kg, e2)) for f in fs]
              for k, fs in pools.items()}
    print(f"verifier done ({time.time() - t0:.0f}s)", flush=True)

    # kgid S_emb back-ends: raw (as t1_10) and LDA fitted on group 1 kgid embeddings
    z = np.load(a.kgid)
    krows, kX = z["rows"], z["emb"].astype(np.float32)
    kX /= np.linalg.norm(kX, axis=1, keepdims=True)
    s = np.load(SEQ)
    g1 = np.flatnonzero(s["group"] == 1)
    tr = np.isin(krows, g1)
    pl = s["player"][krows[tr]]
    print(f"back-end fit: {tr.sum()} group-1 games / {len(np.unique(pl))} players", flush=True)
    backs = {"raw": ArrEmb(krows, kX)}
    for n in a.n_out:
        backs[f"lda{n}"] = ArrEmb(krows, LDA(256, n).fit(kX[tr], pl)(kX))

    saved = {}
    base = {}  # pool -> per-question scores of the t1_10 recipe (raw, w1, tau 0.05)
    for k, fs in pools.items():
        sz = np.concatenate([f.sizes for f in fs])
        sv = np.concatenate([per_question(T.question_scores(f, lg, None, 0.1, 0), f) for f, lg in zip(fs, logits[k])])
        print(f"\n== {k}\n  verifier only      {summary(sv, sz)}", flush=True)
        saved[k] = sv
        S_raw = [T.emb_scores(f, backs["raw"]) for f in fs]
        base[k] = np.concatenate([per_question(T.question_scores(f, lg, None, 0.1, 0, S_emb=S, w_emb=1.0,
                                                                 tau_e=0.05), f)
                                  for f, lg, S in zip(fs, logits[k], S_raw)])
        for name, be in backs.items():
            S_e = S_raw if name == "raw" else [T.emb_scores(f, be) for f in fs]
            se = np.concatenate([per_question(S, f) for S, f in zip(S_e, fs)])
            print(f"  kgid {name:7s} alone {summary(se, sz)}", flush=True)
            for tau in a.tau:
                for w in a.w:
                    sq = np.concatenate([per_question(T.question_scores(f, lg, None, 0.1, 0, S_emb=S, w_emb=w,
                                                                        tau_e=tau, per_n=a.per_n), f)
                                         for f, lg, S in zip(fs, logits[k], S_e)])
                    d = sq - base[k]
                    print(f"  fused {name:7s} w={w} tau={tau} {summary(sq, sz)}  vs t1_10 "
                          f"{d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f}", flush=True)
    if a.save:
        np.savez(a.save, **saved)
    print(f"\ndone ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
