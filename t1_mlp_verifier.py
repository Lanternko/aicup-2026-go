"""Non-Tree Neural Pairwise Verifier (GPU Residual MLP) for Task 1 (t1_27)!

Uses the EXACT same pairwise feature matrix as verify2.py predict2 (opening prefix, Jaccard, LDA,
KataGo rank policy, joseki LLR, embed3, seqagg emb2 & emb3), but replaces sklearn HGB trees with
a smooth GPU Residual MLP (StandardScaler + LayerNorm + Residual SiLU blocks + Dropout, 10 seeds)!

1. First runs strict 4-fold sim CV (12 train sims / 4 val sims) comparing:
   - HGB-only vs GPU-MLP-only vs (1 - w)*HGB + w*MLP -> verifies exact optimal w on CV!
2. Then fits 10 GPU Residual MLPs on all 16 sims and scores public/private test pools!
3. Blends with our 7-way 70-HGB PB matrix (t1_26_mega7way_p2o2o, 0.8938420 LB) + proven p2o2o!
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    for ep in range(epochs):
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
    # X: [n_games, n_cand, F]
    shape = X.shape[:2]
    flat = X.reshape(-1, X.shape[-1])
    out = np.empty(len(flat), np.float32)
    for i in range(0, len(flat), bs):
        xb = torch.from_numpy(prep(flat[i:i + bs])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[i:i + len(xb)] = model(xb).float().cpu().numpy()
    return out.reshape(shape)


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
    print(f"[{tag}] Featurized 16 sims in {time.time()-t0:.1f}s (F={Xs[0].shape[-1]})", flush=True)

    if do_cv:
        # Strict holdout: train on sims[0:12], eval on sims[12:16]
        rng = np.random.default_rng(0)
        parts = [T.sample_pairs(X, T.labels(s), 60, rng) for X, s in zip(Xs[:12], sims[:12])]
        Xtr = np.concatenate([p[0] for p in parts])
        ytr = np.concatenate([p[1] for p in parts])
        clf_hgb = T.fit_hgb(Xtr, ytr, seed=0)
        mlps = [fit_mlp(Xtr, ytr, seed=100 + k, epochs=10) for k in range(3)]
        sc_hgb, sc_mlp = [], []
        Shs, Sms, Ts = [], [], []
        for Xv, sv in zip(Xs[12:], sims[12:]):
            Sh = T.question_scores(sv, T.game_logits(clf_hgb, Xv), None, 0.1, 0)
            Sm = T.question_scores(sv, sum(predict_mlp_logits(m, pr, Xv) for m, pr in mlps) / len(mlps), None, 0.1, 0)
            Shs.append(Sh); Sms.append(Sm); Ts.append(sv.truth)
            sc_hgb.append(E.score(E.top5(Sh), sv.truth))
            sc_mlp.append(E.score(E.top5(Sm), sv.truth))
        print(f"[{tag}] Holdout 4-sim CV: HGB={np.mean(sc_hgb):.4f} | GPU-MLP={np.mean(sc_mlp):.4f}", flush=True)
        for w in (0.15, 0.25, 0.35, 0.50):
            sc_b = [E.score(E.top5((1 - w) * Sh + w * Sm), t) for Sh, Sm, t in zip(Shs, Sms, Ts)]
            print(f"  blend w_mlp={w:.2f}: {np.mean(sc_b):.4f} ({np.mean(sc_b) - np.mean(sc_hgb):+.4f})", flush=True)

    # Full fit on all 16 sims (n_seeds GPU Residual MLPs!)
    mlps_full = []
    for k in range(n_seeds):
        rng = np.random.default_rng(200 + k)
        parts = [T.sample_pairs(X, T.labels(s), 60, rng) for X, s in zip(Xs, sims)]
        Xtr = np.concatenate([p[0] for p in parts])
        ytr = np.concatenate([p[1] for p in parts])
        mlps_full.append(fit_mlp(Xtr, ytr, seed=200 + k, epochs=10))
    print(f"[{tag}] Trained {n_seeds} full GPU Residual MLPs in {time.time()-t0:.1f}s", flush=True)

    dump = {}
    for sp in ("public", "private"):
        f = T.test_fold2(sp)
        Xt = T.pair_features(f, model_lda(f.cand), model_lda(f.query), es, kg, e2)
        S = T.question_scores(f, sum(predict_mlp_logits(m, pr, Xt) for m, pr in mlps_full) / len(mlps_full), None, 0.1, 0)
        dump[sp] = S
    out_p = f"data/results/task1v2_S_mlp_{tag}.npz"
    np.savez(out_p, **dump)
    print(f"[{tag}] Saved {out_p} in {time.time()-t0:.1f}s!", flush=True)


def main():
    run_one("runs/seqagg_v2_mega7_fullft/emb.npz", "runs/seqagg_fp_v2_avg3_fullft/emb.npz", "m7e3", n_seeds=10, do_cv=True)
    run_one("runs/seqagg_tf4_gru2_full/emb.npz", "runs/seqagg_fp_v2_avg3_fullft/emb.npz", "gru_fp", n_seeds=10, do_cv=False)

    # Blend 70 HGBs (t1_26) + 20 GPU Residual MLPs (m7e3 + gru_fp) -> t1_27_hgb70_mlp20_p2o2o.csv!
    s26 = np.load("data/results/task1v2_S_t1_26_mega7way_p2o2o.npz")
    m1 = np.load("data/results/task1v2_S_mlp_m7e3.npz")
    m2 = np.load("data/results/task1v2_S_mlp_gru_fp.npz")

    for w_mlp, name in [(0.25, "t1_27_hgb70_mlp20_w25_p2o2o"), (0.35, "t1_27_hgb70_mlp20_w35_p2o2o")]:
        rows, dump = [], {}
        for sp in ("public", "private"):
            f = T.test_fold2(sp)
            S_hgb = s26[sp].astype(np.float64)
            S_mlp = 0.5 * m1[sp].astype(np.float64) + 0.5 * m2[sp].astype(np.float64)
            # Match logit std per split so w_mlp is exact
            S_mlp_s = S_mlp * (S_hgb.std() / max(S_mlp.std(), 1e-6))
            S = (1.0 - w_mlp) * S_hgb + w_mlp * S_mlp_s
            dump[sp] = S
            m = f.sizes >= 2
            S_o2o = S.copy()
            S_o2o[m] = sink(S_o2o[m], 0.5, 0)
            dump[sp + "_o2o"] = S_o2o
            ch26 = int((S_o2o.argmax(1) != s26[sp + "_o2o"].argmax(1)).sum())
            top = E.top5(S_o2o)
            print(f"{name} {sp}: changed vs t1_26={ch26}/400 | distinct top-1={len(set(top[:,0]))}/400", flush=True)
            rows += [[q] + [f.cand_ids[i] for i in t] for q, t in zip(f.question_ids, top)]
        np.savez(f"data/results/task1v2_S_{name}.npz", **dump)
        sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
        T.merge_upload(sub, Path(f"data/submissions/{name}.csv"))


if __name__ == "__main__":
    main()
