"""GPU XGBoost Pairwise Verifier (tree_method=hist, device=cuda) for Task 1 (t1_27)!

Complements sklearn HGB (70 models) and GPU ResMLP (20 models) with column-subsampled,
L1/L2-regularized depth-wise XGBoost trees (20 models across m7e3 + gru_fp).
"""
from __future__ import annotations

import time
import numpy as np
import xgboost as xgb

from task1 import eval2 as V, evalkit as E, verify2 as T
from task1.joseki import Jos


def fit_xgb(X: np.ndarray, y: np.ndarray, seed: int):
    clf = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.5,
        min_child_weight=10.0,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        device="cuda",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
    )
    clf.fit(X, y)
    return clf


def predict_xgb_logits(clf, X: np.ndarray) -> np.ndarray:
    shape = X.shape[:2]
    flat = X.reshape(-1, X.shape[-1])
    raw = clf.predict(flat, output_margin=True).astype(np.float32)
    return raw.reshape(shape)


def run_one(emb2_path: str, emb3_path: str, tag: str, n_seeds: int = 10, do_cv: bool = True):
    t0 = time.time()
    T.REL = True
    T.EMB3 = T.Emb(emb3_path)
    T.JOS = Jos()
    et = T.Emb("runs/v3bdev/emb.npz,runs/v3bdev_s1/emb.npz,runs/v3bdev_own/emb.npz")
    es = T.Emb("runs/v3bf/emb.npz,runs/v3bf_s1/emb.npz,runs/v3bf_own/emb.npz")
    e2 = T.Emb(emb2_path)
    kg = T.load_kg()
    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    split = V.get_split(g)
    half_a, _, _ = T.halves(g, split)
    model_lda = V.fit_lda(g.take(np.flatnonzero(g.meta.player_id.isin(half_a).to_numpy())))

    p0 = set(np.load("data/kg1/t1kgx_part0.npz")["erow"].tolist())
    ev = g.meta[g.meta.player_id.isin(set(split["eval_players"]))]
    frac = ev.erow.isin(p0).groupby(ev.player_id).mean()
    gf = g.take(np.flatnonzero(g.meta.player_id.isin(set(frac[frac == 1].index)).to_numpy()))
    sims = [E.build_fold(gf, V.make_split(gf, seed=6000 + k, n_folds=1)["folds"][0]) for k in range(16)]
    Xs = T.featurize(model_lda, sims, et, kg, e2)
    print(f"[XGB-{tag}] Featurized 16 sims in {time.time()-t0:.1f}s (F={Xs[0].shape[-1]})", flush=True)

    if do_cv:
        rng = np.random.default_rng(0)
        parts = [T.sample_pairs(X, T.labels(s), 60, rng) for X, s in zip(Xs[:12], sims[:12])]
        Xtr = np.concatenate([p[0] for p in parts])
        ytr = np.concatenate([p[1] for p in parts])
        clf_hgb = T.fit_hgb(Xtr, ytr, seed=0)
        xgbs = [fit_xgb(Xtr, ytr, seed=300 + k) for k in range(3)]
        sc_hgb, sc_xgb = [], []
        Shs, Sxs, Ts = [], [], []
        for Xv, sv in zip(Xs[12:], sims[12:]):
            Sh = T.question_scores(sv, T.game_logits(clf_hgb, Xv), None, 0.1, 0)
            Sx = T.question_scores(sv, sum(predict_xgb_logits(m, Xv) for m in xgbs) / len(xgbs), None, 0.1, 0)
            Shs.append(Sh); Sxs.append(Sx); Ts.append(sv.truth)
            sc_hgb.append(E.score(E.top5(Sh), sv.truth))
            sc_xgb.append(E.score(E.top5(Sx), sv.truth))
        print(f"[XGB-{tag}] Holdout 4-sim CV: HGB={np.mean(sc_hgb):.4f} | GPU-XGB={np.mean(sc_xgb):.4f}", flush=True)
        for w in (0.15, 0.25, 0.35, 0.50):
            sc_b = [E.score(E.top5((1 - w) * Sh + w * Sx), t) for Sh, Sx, t in zip(Shs, Sxs, Ts)]
            print(f"  blend w_xgb={w:.2f}: {np.mean(sc_b):.4f} ({np.mean(sc_b) - np.mean(sc_hgb):+.4f})", flush=True)

    xgbs_full = []
    for k in range(n_seeds):
        rng = np.random.default_rng(400 + k)
        parts = [T.sample_pairs(X, T.labels(s), 60, rng) for X, s in zip(Xs, sims)]
        Xtr = np.concatenate([p[0] for p in parts])
        ytr = np.concatenate([p[1] for p in parts])
        xgbs_full.append(fit_xgb(Xtr, ytr, seed=400 + k))
    print(f"[XGB-{tag}] Trained {n_seeds} full GPU XGBoosts in {time.time()-t0:.1f}s", flush=True)

    dump = {}
    for sp in ("public", "private"):
        f = T.test_fold2(sp)
        Xt = T.pair_features(f, model_lda(f.cand), model_lda(f.query), es, kg, e2)
        S = T.question_scores(f, sum(predict_xgb_logits(m, Xt) for m in xgbs_full) / len(xgbs_full), None, 0.1, 0)
        dump[sp] = S
    out_p = f"data/results/task1v2_S_xgb_{tag}.npz"
    np.savez(out_p, **dump)
    print(f"[XGB-{tag}] Saved {out_p} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    run_one("runs/seqagg_v2_mega7_fullft/emb.npz", "runs/seqagg_fp_v2_avg3_fullft/emb.npz", "m7e3", n_seeds=10, do_cv=True)
    run_one("runs/seqagg_tf4_gru2_full/emb.npz", "runs/seqagg_fp_v2_avg3_fullft/emb.npz", "gru_fp", n_seeds=10, do_cv=False)
