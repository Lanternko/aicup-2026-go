"""Error anatomy / oracle bounds / candidate-games scaling on the 4 H1 folds (11-17 diagnostic battery).

    python -m task1.diag --emb2 runs/seqagg_avg4/emb.npz [--extra runs/kgid1/emb.npz] [--out runs/diag]

Systems scored per question (all on the same H1 folds as candloo's H1 pool):
  V      the t1_13 verifier (HGB on 16 sims; emb = trio, emb2 = seqagg, KataGo rank features, REL)
  seq    seqagg embedding alone (question mean vs candidate mean, cosine)
  trio   trio embedding alone
  lda    hand-feature LDA alone
  extra  any --extra embedding alone (e.g. kgid1)
Reports:
  1  where V loses: rank of the truth (bucketed) and the share of the lost score per bucket; re-rank oracles
     (score if a perfect re-ranker fixed every question whose truth is within the top k)
  2  V by question size x query-game length, handicap, colour mix, the truth's rank; hard players
     (loss concentration, fold-to-fold consistency); hub candidates (wrong top-1s); same-rank confusions
  3  per-question oracle over the systems (and pairwise V+x): how much a perfect switch/fusion could add
  4  candidate games per player 3/5/7/10 (subsampled; V's HGB stays trained on 10-game sims)
Per-question table -> <out>/perq.csv.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import eval2 as V
from . import evalkit as E
from . import kgf1
from . import verify2 as T
from .probedev import FOLD_SEEDS

TRIO = "runs/v3bdev/emb.npz,runs/v3bdev_s1/emb.npz,runs/v3bdev_own/emb.npz"


def truth_rank(S, truth):
    return (S > S[np.arange(len(truth)), truth][:, None]).sum(1)


def sc(rank):
    return np.where(rank < 5, np.exp(-np.minimum(rank, 5)), 0.0)


def sub_cand(f: E.Fold, n: int, seed: int) -> E.Fold:
    """Keep n random candidate games per player."""
    rng = np.random.default_rng(seed)
    keep = np.concatenate([rng.permutation(np.flatnonzero(f.cand_owner == c))[:n] for c in range(len(f.cand_ids))])
    keep.sort()
    return E.Fold(f.cand.take(keep), f.cand_owner[keep], f.cand_ids, f.query, f.query_owner, f.question_ids,
                  f.truth, f.sizes)


def pct(x):
    return f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trio", default=TRIO)
    ap.add_argument("--emb2", default="runs/seqagg_avg4/emb.npz")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--ncand", type=int, nargs="*", default=[3, 5, 7])
    ap.add_argument("--out", default="runs/diag")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    split = V.get_split(g)
    half_a, _, _ = T.halves(g, split)
    sub = lambda P: g.take(np.flatnonzero(g.meta.player_id.isin(set(P)).to_numpy()))
    gh = sub(np.load("data/kg1/H1_players.npy", allow_pickle=True))
    folds = [E.build_fold(gh, V.make_split(gh, seed=s, n_folds=1)["folds"][0]) for s in FOLD_SEEDS]

    own, e2 = T.Emb(a.trio), T.Emb(a.emb2)
    kg = kgf1.KG("data/kg1/t1kg_featB.npz")
    model = V.fit_lda(sub(half_a))
    p0 = set(np.load("data/kg1/t1kgx_part0.npz")["erow"].tolist())
    ev = g.meta[g.meta.player_id.isin(set(split["eval_players"]))]
    frac = ev.erow.isin(p0).groupby(ev.player_id).mean()
    gf = sub(frac[frac == 1].index)
    sims = [E.build_fold(gf, V.make_split(gf, seed=6000 + k, n_folds=1)["folds"][0]) for k in range(16)]
    T.REL, T.REL_GROUPS = True, ("rank",)
    rng = np.random.default_rng(0)
    parts = [T.sample_pairs(T.pair_features(s, model(s.cand), model(s.query), own, kg, e2), T.labels(s), 60, rng)
             for s in sims]
    clf = T.fit_hgb(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), seed=0)
    print(f"HGB fitted ({time.time() - t0:.0f}s)", flush=True)

    extras = {Path(p).parent.name: T.Emb(p) for p in a.extra}

    def systems(f):
        S = {"V": T.question_scores(f, T.game_logits(clf, T.pair_features(f, model(f.cand), model(f.query), own,
                                                                           kg, e2)), None, 0.1, 0),
             "seq": T.emb_scores(f, e2), "trio": T.emb_scores(f, own),
             "lda": V.scores(f, model(f.cand), model(f.query), "mean")}
        for k, e in extras.items():
            S[k] = T.emb_scores(f, e)
        return S

    # ---------------------------------------------------------------- per-question table
    from common.features import SCALAR_NAMES
    i_len = SCALAR_NAMES.index("n_total")
    rows, Sall = [], []
    for fi, f in enumerate(folds):
        S = systems(f)
        Sall.append(S)
        np.savez(out / f"S_fold{fi}.npz", truth=f.truth, sizes=f.sizes, cand_erow=f.cand.meta.erow.to_numpy(),
                 cand_owner=f.cand_owner, query_erow=f.query.meta.erow.to_numpy(), query_owner=f.query_owner,
                 query_black=(f.query.meta.color.to_numpy() == "B"), **S)
        qm = f.query.meta
        qlen = np.bincount(f.query_owner, f.query.scal[:, i_len]) / np.bincount(f.query_owner)
        qhd = np.bincount(f.query_owner, (qm.hd.to_numpy() > 0).astype(float)) / np.bincount(f.query_owner)
        qblack = np.bincount(f.query_owner, (qm.color.to_numpy() == "B").astype(float)) / np.bincount(f.query_owner)
        cm = f.cand.meta
        prank = cm.groupby(f.cand_owner)["rank"].first().to_numpy() if "rank" in cm else np.full(len(f.cand_ids), "")
        rk = {k: truth_rank(s, f.truth) for k, s in S.items()}
        top1 = np.argmax(S["V"], 1)
        for q in range(len(f.truth)):
            r = {"fold": fi, "q": q, "player": f.cand_ids[f.truth[q]], "size": int(f.sizes[q]),
                 "len": float(qlen[q]), "hd": float(qhd[q]), "black": float(qblack[q]),
                 "prank": str(prank[f.truth[q]]), "top1": f.cand_ids[top1[q]], "top1_rank": str(prank[top1[q]])}
            for k in S:
                r[f"r_{k}"] = int(rk[k][q])
            rows.append(r)
        print(f"fold {fi} scored ({time.time() - t0:.0f}s)", flush=True)
    d = pd.DataFrame(rows)
    for k in Sall[0]:
        d[f"s_{k}"] = sc(d[f"r_{k}"].to_numpy())
    d.to_csv(out / "perq.csv", index=False)
    loss = 1 - d.s_V

    print("\n== 0. scores per system (H1 4 folds)")
    for k in Sall[0]:
        print(f"  {k:8s} {d[f's_{k}'].mean():.4f}  " + "  ".join(f"@{n} {d[d['size'] == n][f's_{k}'].mean():.4f}"
                                                         for n in sorted(d['size'].unique())))

    print("\n== 1. rank of the truth under V (share of questions / share of the lost score)")
    bins = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, 10 ** 6)]
    for lo, hi in bins:
        m = (d.r_V >= lo) & (d.r_V <= hi)
        by = "  ".join(f"@{n} {pct(((d.r_V >= lo) & (d.r_V <= hi))[d['size'] == n].mean())}" for n in sorted(d['size'].unique()))
        print(f"  rank {lo:3d}-{hi if hi < 10 ** 6 else 'inf':>4}: {pct(m.mean())} of q, {pct(loss[m].sum() / loss.sum())} of loss | {by}")
    print("  re-rank oracle (a perfect re-ranker fixes every truth within the top k):")
    for k in (2, 3, 5, 10, 20, 50):
        print(f"    top-{k:<3d} {np.where(d.r_V < k, 1.0, d.s_V).mean():.4f}   "
              + "  ".join(f"@{n} {np.where(d.r_V < k, 1.0, d.s_V)[d['size'] == n].mean():.4f}" for n in sorted(d['size'].unique())))

    print("\n== 2. V by slice")
    d["len_bin"] = pd.qcut(d.len, 4, labels=["short", "mid-", "mid+", "long"])
    d["hd_bin"] = np.where(d.hd > 0, "handicap", "even")
    d["col_bin"] = np.select([d.black == 1, d.black == 0], ["all B", "all W"], "mixed")
    for col in ("len_bin", "hd_bin", "col_bin", "prank"):
        t = d.pivot_table(index=col, columns="size", values="s_V", aggfunc="mean", observed=True).round(3)
        t["all"] = d.groupby(col, observed=True).s_V.mean().round(3)
        t["n_q"] = d.groupby(col, observed=True).size()
        print(f"-- {col}\n{t.to_string()}")
    print(f"  query length quartile edges: {np.quantile(d.len, [0.25, 0.5, 0.75]).round(0)}")

    print("\n-- hard players (truth player's mean loss over all their questions in the 4 folds)")
    pl = d.assign(loss=loss).groupby("player").agg(loss=("loss", "mean"), n=("loss", "size"), tot=("loss", "sum"))
    tot = pl.tot.sort_values(ascending=False)
    for p in (0.05, 0.1, 0.2, 0.5):
        k = max(1, int(len(tot) * p))
        print(f"  worst {int(p * 100):2d}% of players ({k}) carry {pct(tot.iloc[:k].sum() / tot.sum())} of the loss "
              f"(they have {pct(pl.loc[tot.index[:k]].n.sum() / pl.n.sum())} of the questions)")
    a01 = d[d.fold < 2].assign(loss=loss).groupby("player").loss.mean()
    a23 = d[d.fold >= 2].assign(loss=loss).groupby("player").loss.mean()
    j = a01.index.intersection(a23.index)
    print(f"  player loss consistency, folds 0-1 vs 2-3 (Spearman, {len(j)} players): "
          f"{a01[j].corr(a23[j], method='spearman'):.3f}")
    if (d.prank != "").any():
        print("  hard players' rank mix vs everyone:")
        hard = set(tot.index[: int(len(tot) * 0.2)])
        r_all = d.drop_duplicates("player").prank.value_counts(normalize=True)
        r_hard = d[d.player.isin(hard)].drop_duplicates("player").prank.value_counts(normalize=True)
        print(pd.DataFrame({"all": r_all, "hard20%": r_hard}).fillna(0).round(3).to_string())

    wrong = d[d.r_V > 0]
    hub = wrong.top1.value_counts()
    print(f"\n-- hub candidates: {len(wrong)} wrong top-1s go to {hub.size} candidates; "
          f"top 5% of those take {pct(hub.iloc[:max(1, hub.size // 20)].sum() / len(wrong))}; max {hub.iloc[0]}")
    if (d.prank != "").any():
        same = (wrong.prank == wrong.top1_rank).mean()
        base = []
        for f in folds:
            pr = f.cand.meta.groupby(f.cand_owner)["rank"].first().to_numpy()
            vc = pd.Series(pr).value_counts(normalize=True)
            base.append(float((vc ** 2).sum()))
        print(f"  wrong top-1 has the truth's rank: {pct(same)} (random candidate: {pct(np.mean(base))})")

    print("\n== 3. per-question oracle (max over systems of the per-question score)")
    names = list(Sall[0])
    print(f"  oracle all {names}: {d[[f's_{k}' for k in names]].max(1).mean():.4f}  (V {d.s_V.mean():.4f})")
    for k in names[1:]:
        both = d[["s_V", f"s_{k}"]].max(1)
        print(f"  V + {k:8s}: {both.mean():.4f}  ({k} better on {pct((d[f's_{k}'] > d.s_V).mean())} of q, "
              f"worse on {pct((d[f's_{k}'] < d.s_V).mean())})")
    # rank-level agreement: questions every system misses (truth outside everyone's top 5)
    miss = np.all([d[f"r_{k}"] >= 5 for k in names], 0)
    print(f"  truth outside the top 5 of every system: {pct(miss.mean())} of q "
          + "  ".join(f"@{n} {pct(miss[d['size'] == n].mean())}" for n in sorted(d['size'].unique())))

    print("\n== 4. candidate games per player (V's HGB trained on 10-game sims; seq/trio need no training)")
    for n in a.ncand + [10]:
        res = {}
        for fi, f in enumerate(folds):
            fs = sub_cand(f, n, 77 + fi) if n < 10 else f
            S = Sall[fi] if n == 10 else systems(fs)
            for k, s in S.items():
                res.setdefault(k, []).append(sc(truth_rank(s, f.truth)))
        print(f"  n={n:2d}  " + "  ".join(f"{k} {np.concatenate(v).mean():.4f}" for k, v in res.items()), flush=True)
    print(f"\ndone ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
