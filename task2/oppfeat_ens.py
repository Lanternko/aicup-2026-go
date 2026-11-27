"""E-153: Multi-model cosine-averaged opponent-ID features (+ continuous player sub-rank!).

    python oppfeat_ens.py --runs runs/m1,runs/m2,runs/m3 --set setkfl/set_pfkfxa.npz --keep 1.0 --out setkfl/soid_ens_k100.npz

Two upgrades over oppfeat.py:
1. Averages cosine similarity matrices across M SeqAgg models BEFORE top-1 / top-10 retrieval:
     sim_ens = (1/M) * sum_m (e_m @ W_m.T)
   Noise cancels out before retrieval, boosting both top-1 accuracy and open-set margin (c1 - c2).
2. Continuous player sub-rank: for every gallery class (training player), computes their continuous
   mean kgft own-rank estimate (from set_pfkfxa.npz) so SplitNet knows whether a matched "3D" opponent
   is a weak 3D (2.8) or a strong 3D (3.8), plus the class's game count (reliability).
"""
from __future__ import annotations

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma list of SeqAgg run dirs with same gallery")
    ap.add_argument("--seq", default="task2_seq.npz")
    ap.add_argument("--players", default="task2_player.npy")
    ap.add_argument("--set", default="setkfl/set_pfkfla.npz")
    ap.add_argument("--keep", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs = [r.strip() for r in a.runs.split(",") if r.strip()]
    s = np.load(a.seq)
    label, group = s["label"], s["group"]
    pl = np.load(a.players)

    czs = [np.load(f"{r}/classes.npz") for r in runs]
    cls = czs[0]["cls_players"]
    for c in czs[1:]:
        assert np.array_equal(c["cls_players"], cls), "gallery mismatch across --runs"
    Ws = [c["W"].astype(np.float32) for c in czs]

    first = np.full(pl.max() + 1, -1)
    first[pl[pl >= 0][::-1]] = np.flatnonzero(pl >= 0)[::-1]
    crank = label[first[cls]].astype(np.int64)
    cls_of = np.full(pl.max() + 2, -1, np.int64)
    cls_of[cls] = np.arange(len(cls))
    kept = np.ones(len(cls), bool) if a.keep >= 1 else np.random.default_rng(1000 + a.seed).random(len(cls)) < a.keep
    allc = np.ones(len(cls), bool)

    # Class reliability (log1p game count in gallery)
    gal_cnt = np.bincount(pl[pl >= 0], minlength=pl.max() + 1)[cls].astype(np.float32)
    c_logcnt = np.log1p(gal_cnt) / 6.0

    # Continuous player sub-rank from set file (expected own rank from first 10 policy mean log-probs if available)
    zs = np.load(a.set)
    tr, te = zs["tr_rows"], zs["te_rows"]
    uval = np.unique(s["val_rows"])
    c_subrank = crank.astype(np.float32) / 9.0
    if "tr_X" in zs.files and zs["tr_X"].shape[1] >= 13:
        # Columns 3..13 in set_pfkfla are mean logp per rank for own side (10 ranks)
        tr_lp = zs["tr_X"][:, 3:13].astype(np.float32)
        tr_lp = np.nan_to_num(tr_lp, nan=-10.0)
        tr_lp -= tr_lp.max(1, keepdims=True)
        tr_p = np.exp(tr_lp)
        tr_p /= np.maximum(tr_p.sum(1, keepdims=True), 1e-8)
        tr_er = (tr_p * np.arange(10, dtype=np.float32)[None]).sum(1)
        tr_cls = cls_of[pl[tr]]
        ok_c = tr_cls >= 0
        sr_sum = np.zeros(len(cls), np.float64)
        sr_cnt = np.zeros(len(cls), np.float64)
        np.add.at(sr_sum, tr_cls[ok_c], tr_er[ok_c])
        np.add.at(sr_cnt, tr_cls[ok_c], 1.0)
        has = sr_cnt > 0
        c_subrank[has] = (sr_sum[has] / sr_cnt[has] / 9.0).astype(np.float32)

    def load_multi(names, rows_wanted):
        embs = []
        for rdir in runs:
            zlist = [np.load(f"{rdir}/pred_{n}.npz") for n in names]
            rows = np.concatenate([z["rows"] for z in zlist])
            emb = np.concatenate([z["emb"] for z in zlist])
            o = np.argsort(rows)
            i = o[np.searchsorted(rows[o], rows_wanted)]
            assert np.array_equal(rows[i], rows_wanted)
            embs.append(emb[i])
        return embs

    def top2_ens(embs, mask, self_cls=None):
        N = len(embs[0])
        M = len(embs)
        ok = np.linalg.norm(embs[0], axis=1) > 1e-6
        c1 = np.zeros(N, np.float32)
        c2 = np.zeros(N, np.float32)
        r1 = np.zeros(N, np.int64)
        S = np.zeros((N, 28), np.float32)  # 24 soft + 4 extra (subrank top1, subrank soft, logcnt top1, c1-c5)
        for i in range(0, N, 4096):
            bs = min(4096, N - i)
            sim = np.zeros((bs, len(cls)), np.float32)
            for m in range(M):
                x = embs[m][i:i + bs].astype(np.float32)
                nrm = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
                sim += (x / nrm) @ Ws[m].T
            sim /= M
            sim[:, ~mask] = -9.0
            if self_cls is not None:
                sc = self_cls[i:i + bs]
                j = np.flatnonzero(sc >= 0)
                sim[j, sc[j]] = -9.0
            ix = np.argpartition(-sim, 2, axis=1)[:, :2]
            sv = np.take_along_axis(sim, ix, 1)
            o = np.argsort(-sv, axis=1)
            ix, sv = np.take_along_axis(ix, o, 1), np.take_along_axis(sv, o, 1)
            c1[i:i + bs], c2[i:i + bs], r1[i:i + bs] = sv[:, 0], sv[:, 1], crank[ix[:, 0]]
            kx = np.argpartition(-sim, 10, axis=1)[:, :10]
            kv = np.take_along_axis(sim, kx, 1)
            kr = crank[kx]
            ksr = c_subrank[kx]
            ksort = np.sort(kv, axis=1)[:, ::-1]
            cols = [kv.mean(1, keepdims=True), (kv.max(1) - kv.min(1))[:, None]]
            w02 = None
            for tau in (0.02, 0.05):
                w = np.exp((kv - kv.max(1, keepdims=True)) / tau)
                w /= w.sum(1, keepdims=True)
                if tau == 0.02:
                    w02 = w
                h = np.zeros((bs, 10), np.float32)
                np.add.at(h, (np.repeat(np.arange(bs), 10), kr.ravel()), w.ravel())
                cols += [h, (w * kr).sum(1, keepdims=True) / 9.0]
            cols += [
                c_subrank[ix[:, 0]][:, None],
                (w02 * ksr).sum(1, keepdims=True),
                c_logcnt[ix[:, 0]][:, None],
                (ksort[:, 0] - ksort[:, 4])[:, None],
            ]
            S[i:i + bs] = np.hstack(cols)
        top2_ens.S = S
        return c1, c2, r1, ok

    ho_embs = [np.load(f"{r}/pred_ho.npz")["emb"] for r in runs]
    h1, _, _, _ = top2_ens(ho_embs, allc)
    # Check exact ensemble top-1 on ho
    sim_ho = np.zeros((len(ho_embs[0]), len(cls)), np.float32)
    for m in range(len(runs)):
        x = ho_embs[m].astype(np.float32)
        sim_ho += (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)) @ Ws[m].T
    hit = sim_ho.argmax(1) == czs[0]["ho_lab"]
    edges = np.quantile(h1[hit], [0.35, 0.7])
    print(f"ens({len(runs)} models) classes {len(cls)}, kept {kept.sum()}; held-out top-1 {hit.mean():.4f}; edges {edges.round(3)}", flush=True)

    def feats(c1, c2, r1, ok):
        oh = np.eye(10, dtype=np.float32)[r1]
        X = np.hstack([c1[:, None], (c1 - c2)[:, None], oh, oh * (c1 >= edges[0])[:, None],
                       oh * (c1 >= edges[1])[:, None], top2_ens.S])
        X[~ok] = 0
        return X.astype(np.float16)

    def report(name, c1, r1, ok, target=None):
        top = (c1 >= edges[1]) & ok
        msg = f"{name}: {len(c1)} games, cos>={edges[0]:.3f} {((c1 >= edges[0]) & ok).mean():.3f}, top bucket {top.mean():.3f}"
        if target is not None:
            msg += f", |matched - target| <= 1 there {(np.abs(r1 - target) <= 1)[top].mean():.3f} (exact {(r1 == target)[top].mean():.3f})"
        print(msg, flush=True)

    out = {}
    c1, c2, r1, ok = top2_ens(load_multi([f"trall_opp_{j}" for j in range(8)], tr), kept, cls_of[pl[tr]])
    report("train", c1, r1, ok, label[tr])
    out["tr_E"] = feats(c1, c2, r1, ok)
    c1, c2, r1, ok = top2_ens(load_multi(["valq_opp"], uval), kept)
    report("val", c1, r1, ok, label[uval])
    out["val_E_f0"] = out["val_E_f1"] = feats(c1, c2, r1, ok)
    c1, c2, r1, ok = top2_ens(load_multi(["test_opp"], te), allc)
    for gid, name in ((2, "public"), (3, "private")):
        m = group[te] == gid
        report(name, c1[m], r1[m], ok[m])
    out["te_E_f0"] = out["te_E_f1"] = feats(c1, c2, r1, ok)
    np.savez(a.out, keep=a.keep, edges=edges, **out)
    print(f"wrote {a.out}: {out['tr_E'].shape}", flush=True)


if __name__ == "__main__":
    main()
