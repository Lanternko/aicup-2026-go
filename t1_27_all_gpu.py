"""Unified GPU Pairwise Verifier (ResMLP + XGBoost) for Task 1 (t1_27).

Avoids the torch+sklearn OpenMP spinlock by running HGB CV baseline in a separate
aicup-t1 subprocess! Trains 20 GPU ResMLPs + 20 GPU XGBoosts across (m7e3, gru_fp)
and blends with 70-HGB PB (t1_26 = 0.8938420 LB) using CV-optimal weights + p2o2o.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb

from task1 import eval2 as V, evalkit as E, verify2 as T
from task1.joseki import Jos
from task1.onetoone import sink


class ResMLP(nn.Module):
    def __init__(self, d_in: int, d: int = 256, drop: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d), nn.LayerNorm(d), nn.SiLU())
        self.b1 = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d), nn.LayerNorm(d))
        self.b2 = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d), nn.LayerNorm(d))
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        h = self.inp(x)
        h = F.silu(h + self.b1(h))
        h = F.silu(h + self.b2(h))
        return self.head(h).squeeze(-1)


class Prep:
    def __init__(self, X: np.ndarray):
        self.med = np.nanmedian(X, axis=0).astype(np.float32)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        Xf = np.where(np.isfinite(X), X, self.med)
        self.mu = Xf.mean(0).astype(np.float32)
        self.sd = np.maximum(Xf.std(0).astype(np.float32), 1e-4)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        nan_flag = (~np.isfinite(X)).astype(np.float32)
        Xf = np.where(np.isfinite(X), X, self.med)
        Xn = np.clip((Xf - self.mu) / self.sd, -8.0, 8.0).astype(np.float32)
        return np.hstack([Xn, nan_flag])


def fit_mlp(X: np.ndarray, y: np.ndarray, seed: int, dev: str = "cuda", epochs: int = 10, bs: int = 4096):
    torch.manual_seed(seed)
    prep = Prep(X)
    Xp = prep(X)
    model = ResMLP(Xp.shape[1], d=256, drop=0.2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    n = len(Xp)
    steps = max(1, (n // bs) * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    Xt = torch.from_numpy(Xp).to(dev)
    yt = torch.from_numpy(y.astype(np.float32)).to(dev)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.from_numpy(rng.permutation(n)).to(dev)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(model(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model, prep


@torch.no_grad()
def predict_mlp_logits(model, prep, X: np.ndarray, dev: str = "cuda", bs: int = 16384):
    shape = X.shape[:2]
    flat = X.reshape(-1, X.shape[-1])
    out = np.empty(len(flat), np.float32)
    for i in range(0, len(flat), bs):
        xb = torch.from_numpy(prep(flat[i:i + bs])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[i:i + len(xb)] = model(xb).float().cpu().numpy()
    return out.reshape(shape)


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
    return clf.predict(flat, output_margin=True).astype(np.float32).reshape(shape)


def run_view(emb2_path: str, emb3_path: str, tag: str, n_seeds: int = 10, do_cv: bool = True):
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
    print(f"[{tag}] Featurized 16 sims in {time.time()-t0:.1f}s (F={Xs[0].shape[-1]})", flush=True)

    best_w = (0.20, 0.25)
    if do_cv:
        rng = np.random.default_rng(0)
        parts = [T.sample_pairs(X, T.labels(s), 60, rng) for X, s in zip(Xs[:12], sims[:12])]
        Xtr = np.concatenate([p[0] for p in parts]).astype(np.float32)
        ytr = np.concatenate([p[1] for p in parts])
        print(f"[{tag}] CV train shape={Xtr.shape}, pos={int(ytr.sum())}", flush=True)

        # 1. HGB baseline via clean subprocess (no torch OpenMP conflict!)
        t_hgb = time.time()
        np.savez("/tmp/t1_cv_in.npz", Xtr=Xtr, ytr=ytr, **{f"Xv{i}": Xs[12 + i].astype(np.float32) for i in range(4)})
        subprocess.run(
            [os.path.expanduser("~/venvs/aicup-t1/bin/python"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "t1_cv_hgb_helper.py"),
             "/tmp/t1_cv_in.npz", "/tmp/t1_cv_out.npz"],
            check=True,
        )
        hgb_out = np.load("/tmp/t1_cv_out.npz")
        print(f"[{tag}] HGB 3-seed CV subprocess done in {time.time()-t_hgb:.1f}s", flush=True)

        # 2. GPU ResMLP 3-seed CV
        t_m = time.time()
        mlps = [fit_mlp(Xtr, ytr, seed=100 + k, epochs=10) for k in range(3)]
        print(f"[{tag}] GPU-MLP 3-seed CV done in {time.time()-t_m:.1f}s", flush=True)

        # 3. GPU XGBoost 3-seed CV
        t_x = time.time()
        xgbs = [fit_xgb(Xtr, ytr, seed=300 + k) for k in range(3)]
        print(f"[{tag}] GPU-XGB 3-seed CV done in {time.time()-t_x:.1f}s", flush=True)

        Shs, Sms, Sxs, Ts = [], [], [], []
        for i, (Xv, sv) in enumerate(zip(Xs[12:], sims[12:])):
            Sh = T.question_scores(sv, hgb_out[f"L{i}"], None, 0.1, 0)
            Sm = T.question_scores(sv, sum(predict_mlp_logits(m, pr, Xv) for m, pr in mlps) / len(mlps), None, 0.1, 0)
            Sx = T.question_scores(sv, sum(predict_xgb_logits(m, Xv) for m in xgbs) / len(xgbs), None, 0.1, 0)
            # Standardize scale to Sh
            Sm = Sm * (Sh.std() / max(Sm.std(), 1e-6))
            Sx = Sx * (Sh.std() / max(Sx.std(), 1e-6))
            Shs.append(Sh); Sms.append(Sm); Sxs.append(Sx); Ts.append(sv.truth)

        base_h = np.mean([float(E.score_top5(E.top5(S), t).mean()) for S, t in zip(Shs, Ts)])
        base_m = np.mean([float(E.score_top5(E.top5(S), t).mean()) for S, t in zip(Sms, Ts)])
        base_x = np.mean([float(E.score_top5(E.top5(S), t).mean()) for S, t in zip(Sxs, Ts)])
        print(f"[{tag}] Holdout 4-sim CV: HGB={base_h:.5f} | GPU-MLP={base_m:.5f} | GPU-XGB={base_x:.5f}", flush=True)

        best_sc = base_h
        best_w = (0.0, 0.0)
        for wm in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30):
            for wx in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
                wh = 1.0 - wm - wx
                if wh < 0.35:
                    continue
                sc = np.mean([float(E.score_top5(E.top5(wh * Sh + wm * Sm + wx * Sx), t).mean()) for Sh, Sm, Sx, t in zip(Shs, Sms, Sxs, Ts)])
                if sc > best_sc:
                    best_sc = sc
                    best_w = (wm, wx)
                if wm in (0.0, 0.15, 0.25) and wx in (0.0, 0.15, 0.25, 0.35):
                    print(f"  w=(hgb={wh:.2f}, mlp={wm:.2f}, xgb={wx:.2f}) -> {sc:.5f} ({sc - base_h:+.5f})", flush=True)
        print(f"[{tag}] BEST CV blend: w_mlp={best_w[0]:.2f}, w_xgb={best_w[1]:.2f} -> {best_sc:.5f} ({best_sc - base_h:+.5f})", flush=True)

    # Full 16-sim training: n_seeds GPU ResMLPs + n_seeds GPU XGBoosts
    t_full = time.time()
    mlps_full, xgbs_full = [], []
    for k in range(n_seeds):
        rng = np.random.default_rng(200 + k)
        parts = [T.sample_pairs(X, T.labels(s), 60, rng) for X, s in zip(Xs, sims)]
        Xtr = np.concatenate([p[0] for p in parts]).astype(np.float32)
        ytr = np.concatenate([p[1] for p in parts])
        mlps_full.append(fit_mlp(Xtr, ytr, seed=200 + k, epochs=10))
        xgbs_full.append(fit_xgb(Xtr, ytr, seed=400 + k))
    print(f"[{tag}] Trained {n_seeds} full GPU-MLPs + {n_seeds} full GPU-XGBs in {time.time()-t_full:.1f}s", flush=True)

    dump_m, dump_x = {}, {}
    for sp in ("public", "private"):
        f = T.test_fold2(sp)
        Xt = T.pair_features(f, model_lda(f.cand), model_lda(f.query), es, kg, e2)
        dump_m[sp] = T.question_scores(f, sum(predict_mlp_logits(m, pr, Xt) for m, pr in mlps_full) / len(mlps_full), None, 0.1, 0)
        dump_x[sp] = T.question_scores(f, sum(predict_xgb_logits(m, Xt) for m in xgbs_full) / len(xgbs_full), None, 0.1, 0)
    np.savez(f"data/results/task1v2_S_mlp_{tag}.npz", **dump_m)
    np.savez(f"data/results/task1v2_S_xgb_{tag}.npz", **dump_x)
    print(f"[{tag}] Saved mlp & xgb test scores in {time.time()-t0:.1f}s total!", flush=True)
    return best_w


def main():
    best_w = run_view("runs/seqagg_v2_mega7_fullft/emb.npz", "runs/seqagg_fp_v2_avg3_fullft/emb.npz", "m7e3", n_seeds=10, do_cv=True)
    run_view("runs/seqagg_tf4_gru2_full/emb.npz", "runs/seqagg_fp_v2_avg3_fullft/emb.npz", "gru_fp", n_seeds=10, do_cv=False)

    s26 = np.load("data/results/task1v2_S_t1_26_mega7way_p2o2o.npz")
    m1 = np.load("data/results/task1v2_S_mlp_m7e3.npz")
    m2 = np.load("data/results/task1v2_S_mlp_gru_fp.npz")
    x1 = np.load("data/results/task1v2_S_xgb_m7e3.npz")
    x2 = np.load("data/results/task1v2_S_xgb_gru_fp.npz")

    wm_cv, wx_cv = best_w
    candidates = [
        (wm_cv, wx_cv, "t1_27_mega3fam_cvopt_p2o2o"),
        (0.20, 0.25, "t1_27_mega3fam_m20_x25_p2o2o"),
        (0.25, 0.00, "t1_27_hgb70_mlp20_w25_p2o2o"),
        (0.00, 0.30, "t1_27_hgb70_xgb20_w30_p2o2o"),
    ]
    for wm, wx, name in candidates:
        wh = 1.0 - wm - wx
        rows, dump = [], {}
        for sp in ("public", "private"):
            f = T.test_fold2(sp)
            Sh = s26[sp].astype(np.float64)
            Sm = 0.5 * m1[sp].astype(np.float64) + 0.5 * m2[sp].astype(np.float64)
            Sx = 0.5 * x1[sp].astype(np.float64) + 0.5 * x2[sp].astype(np.float64)
            Sm = Sm * (Sh.std() / max(Sm.std(), 1e-6))
            Sx = Sx * (Sh.std() / max(Sx.std(), 1e-6))
            S = wh * Sh + wm * Sm + wx * Sx
            dump[sp] = S
            m = f.sizes >= 2
            S_o2o = S.copy()
            S_o2o[m] = sink(S_o2o[m], 0.5, 0)
            dump[sp + "_o2o"] = S_o2o
            ch26 = int((S_o2o.argmax(1) != s26[sp + "_o2o"].argmax(1)).sum())
            top = E.top5(S_o2o)
            print(f"{name} (h={wh:.2f},m={wm:.2f},x={wx:.2f}) {sp}: ch_vs_t26={ch26}/400 | distinct={len(set(top[:,0]))}/400", flush=True)
            rows += [[q] + [f.cand_ids[i] for i in t] for q, t in zip(f.question_ids, top)]
        np.savez(f"data/results/task1v2_S_{name}.npz", **dump)
        sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
        T.merge_upload(sub, Path(f"data/submissions/{name}.csv"))


if __name__ == "__main__":
    main()
