"""Fuse the LDA baseline with a learned embedding (``task1.embed`` output) for Task 1.

    python -m task1.fuse --emb data/runs/v1/emb.npz eval
    python -m task1.fuse --emb data/runs/v1/emb.npz predict --alpha 0.5

Each similarity matrix is z-scored over its entries, then S = alpha * S_lda + (1 - alpha) * S_emb,
followed by the Hungarian one-to-one re-rank (``baseline.assign_rerank``). Row alignment: the
embedding rows index ``data/seq/task1_seq.npz``; eval folds use its ``fold{f}_*`` arrays (built in
the same order as ``evalkit.build_fold``) and test rows are groups 2..5 in long-CSV order, which is
also the order of ``evalkit.test_fold``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import baseline as B
from . import evalkit as E

SEQ = Path("data/seq/task1_seq.npz")
ALPHAS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)


def load_emb(path: Path) -> np.ndarray:
    e = np.load(path)
    n = len(np.load(SEQ)["group"])
    E_all = np.zeros((n, e["emb"].shape[1]), np.float32)
    E_all[e["rows"]] = e["emb"].astype(np.float32)
    print(f"{path}: epoch {int(e['epoch'])}, {len(e['rows'])} rows")
    return E_all


def zs(S):
    return (S - S.mean()) / S.std()


def emb_scores(fold: E.Fold, Vc, Vq):
    return B.cosine_scores(fold, Vc, Vq)


def run_eval(emb: np.ndarray):
    g = E.load_train_black()
    split = E.get_split(g)
    seq = np.load(SEQ)
    is_eval = g.meta.player_id.isin(set(split["eval_players"])).to_numpy()
    lda = B.fit_model(B.METHODS["lda"], g.take(np.flatnonzero(~is_eval)))
    rows = []
    for f, fd in enumerate(split["folds"]):
        fold = E.build_fold(g, fd)
        S_l = zs(B.cosine_scores(fold, lda(fold.cand), lda(fold.query)))
        S_e = zs(emb_scores(fold, emb[seq[f"fold{f}_cand"]], emb[seq[f"fold{f}_query"]]))
        for a in ALPHAS:
            S = a * S_l + (1 - a) * S_e
            rows.append({"fold": f, "alpha": a, "rerank": "plain", **E.report(S, fold)})
            rows.append({"fold": f, "alpha": a, "rerank": "assign", **E.report(B.assign_rerank(S), fold)})
    df = pd.DataFrame(rows).groupby(["alpha", "rerank"]).mean(numeric_only=True).drop(columns="fold")
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(df)
    return df


def run_predict(emb: np.ndarray, alpha: float, tag: str):
    g = E.load_train_black()
    lda = B.fit_model(B.METHODS["lda"], g)
    group = np.load(SEQ)["group"]
    out = []
    for gi, split in ((2, "public"), (4, "private")):
        fold = E.test_fold(split)
        Vc, Vq = emb[group == gi], emb[group == gi + 1]
        assert len(Vc) == len(fold.cand_owner) and len(Vq) == len(fold.query_owner)
        S = alpha * zs(B.cosine_scores(fold, lda(fold.cand), lda(fold.query))) + \
            (1 - alpha) * zs(emb_scores(fold, Vc, Vq))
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
    ap.add_argument("--emb", type=Path, required=True)
    ap.add_argument("cmd", choices=["eval", "predict"])
    ap.add_argument("--alpha", type=float, default=0.5)
    a = ap.parse_args()
    emb = load_emb(a.emb)
    if a.cmd == "eval":
        run_eval(emb)
    else:
        run_predict(emb, a.alpha, a.emb.parent.name)
