"""Fuse the LDA baseline with one or more learned embeddings (``task1.embed`` output) for Task 1.

    python -m task1.fuse --emb data/runs/v1/emb.npz [more.npz ...] eval
    python -m task1.fuse --emb data/runs/final_s*/emb.npz predict --alpha 0.5 --tag final3

Each similarity matrix is z-scored over its entries; the embedding matrices are averaged
(ensemble), then S = alpha * S_lda + (1 - alpha) * S_emb, followed by the Hungarian one-to-one
re-rank (``baseline.assign_rerank``). ``eval`` reports the two 400-player folds and a harder
800-player pool (both folds merged). Row alignment: embedding rows index
``data/seq/task1_seq.npz``; eval folds use its ``fold{f}_*`` arrays (built in the same order as
``evalkit.build_fold``) and test rows are groups 2..5 in long-CSV order, which is also the order of
``evalkit.test_fold``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import baseline as B
from . import evalkit as E

SEQ = Path("data/seq/task1_seq.npz")
ALPHAS = (0.0, 0.35, 0.5, 0.65, 1.0)


def load_emb(path: Path, n: int) -> np.ndarray:
    e = np.load(path)
    E_all = np.zeros((n, e["emb"].shape[1]), np.float32)
    E_all[e["rows"]] = e["emb"].astype(np.float32)
    print(f"{path}: epoch {int(e['epoch'])}, {len(e['rows'])} rows")
    return E_all


def zs(S):
    return (S - S.mean()) / S.std()


def emb_scores(fold: E.Fold, embs: list[np.ndarray], cand_rows, query_rows) -> np.ndarray:
    return np.mean([zs(B.cosine_scores(fold, X[cand_rows], X[query_rows])) for X in embs], 0)


def merge_folds(a: E.Fold, b: E.Fold) -> E.Fold:
    nc, nq = len(a.cand_ids), len(a.question_ids)
    return E.Fold(E.concat([a.cand, b.cand]), np.concatenate([a.cand_owner, b.cand_owner + nc]),
                  a.cand_ids + b.cand_ids, E.concat([a.query, b.query]),
                  np.concatenate([a.query_owner, b.query_owner + nq]),
                  a.question_ids + [f"b_{q}" for q in b.question_ids],
                  np.concatenate([a.truth, b.truth + nc]), np.concatenate([a.sizes, b.sizes]))


def run_eval(embs: list[np.ndarray]):
    g = E.load_train_black()
    split = E.get_split(g)
    seq = np.load(SEQ)
    is_eval = g.meta.player_id.isin(set(split["eval_players"])).to_numpy()
    lda = B.fit_model(B.METHODS["lda"], g.take(np.flatnonzero(~is_eval)))
    folds = [E.build_fold(g, fd) for fd in split["folds"]]
    cases = [(f"fold{f}", folds[f], seq[f"fold{f}_cand"], seq[f"fold{f}_query"]) for f in range(len(folds))]
    cases.append(("pool800", merge_folds(*folds), np.concatenate([seq["fold0_cand"], seq["fold1_cand"]]),
                  np.concatenate([seq["fold0_query"], seq["fold1_query"]])))
    rows = []
    for name, fold, cr, qr in cases:
        S_l = zs(B.cosine_scores(fold, lda(fold.cand), lda(fold.query)))
        S_e = emb_scores(fold, embs, cr, qr)
        for a in ALPHAS:
            S = a * S_l + (1 - a) * S_e
            for rr, M in (("plain", S), ("assign", B.assign_rerank(S))):
                r = E.report(M, fold)
                rows.append({"case": "pool800" if name == "pool800" else "fold_avg", "alpha": a, "rerank": rr,
                             "score": r["score"], "top1": r["top1"], "@5": r["score@5"],
                             "errors": int(round((1 - r["top1"]) * len(fold.truth)))})
    df = pd.DataFrame(rows).groupby(["case", "rerank", "alpha"]).agg(
        {"score": "mean", "top1": "mean", "@5": "mean", "errors": "sum"})
    with pd.option_context("display.width", 200, "display.precision", 4, "display.max_rows", 100):
        print(df)
    return df


def run_predict(embs: list[np.ndarray], alpha: float, tag: str):
    g = E.load_train_black()
    lda = B.fit_model(B.METHODS["lda"], g)
    group = np.load(SEQ)["group"]
    out = []
    for gi, split in ((2, "public"), (4, "private")):
        fold = E.test_fold(split)
        cr, qr = np.flatnonzero(group == gi), np.flatnonzero(group == gi + 1)
        assert len(cr) == len(fold.cand_owner) and len(qr) == len(fold.query_owner)
        S = alpha * zs(B.cosine_scores(fold, lda(fold.cand), lda(fold.query))) + \
            (1 - alpha) * emb_scores(fold, embs, cr, qr)
        for q, top in zip(fold.question_ids, E.top5(B.assign_rerank(S))):
            out.append([q] + [fold.cand_ids[i] for i in top])
    sub = pd.DataFrame(out, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
    B.validate(sub)
    path = B.OUT_DIR / f"task1_fuse_{tag}_a{alpha}.csv"
    B.OUT_DIR.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=Path, nargs="+", required=True)
    ap.add_argument("cmd", choices=["eval", "predict"])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    n = len(np.load(SEQ)["group"])
    embs = [load_emb(p, n) for p in a.emb]
    if a.cmd == "eval":
        run_eval(embs)
    else:
        run_predict(embs, a.alpha, a.tag or a.emb[0].parent.name)
