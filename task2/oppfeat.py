"""E-145: per-game opponent-identification features for the set model (``setmodel.py --oid``).

    python oppfeat.py --run runs/oppid_g --set setkfl/set_pfkfla.npz --keep 0.75 --out setkfl/oid_k75.npz

For every game the opponent-side embedding (``oppid.py predict``: trall_opp_0..7, valq_opp, test_opp) is compared with
the class matrix of the gate model (validation players are not classes). Features (32): top-1 cosine, top-1 minus
top-2, the matched class's rank one-hot, and that one-hot again gated by the two confidence levels oppid_eval uses
(cosine >= the 0.35 / 0.7 quantile of the held-out hits).

--keep drops a random share of the classes for the training and validation games, to imitate the share of opponents
who are training players (f ~ 0.8 * keep; public ~0.6, private ~0.4). Test games always use every class. For a
training game the target player's own class is masked: the trunk was trained on that game with that label.
"""
from __future__ import annotations

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/oppid_g")
    ap.add_argument("--seq", default="task2_seq.npz")
    ap.add_argument("--players", default="task2_player.npy")
    ap.add_argument("--set", default="setkfl/set_pfkfla.npz", help="any set file: gives the row order")
    ap.add_argument("--keep", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--soft", action="store_true",
                    help="round 3: add the cosine-weighted rank histogram of the 10 nearest classes (softmax at "
                         "temperatures 0.02 and 0.05), their mean cosine and the weighted mean rank: 24 more columns")
    ap.add_argument("--rich", action="store_true",
                    help="P3: --soft plus full-gallery CosFace-scale (s=30) rank posterior, class/rank entropy, "
                         "top-1/top-5 posterior prob, and top-10 spread: 18 more columns (74 total)")
    ap.add_argument("--side", choices=["opp", "own"], default="opp",
                    help="which side's embeddings to match against W (default: opp)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.rich:
        a.soft = True
    s = np.load(a.seq)
    label, group = s["label"], s["group"]
    pl = np.load(a.players)
    cz = np.load(f"{a.run}/classes.npz")
    W, cls = cz["W"].astype(np.float32), cz["cls_players"]
    first = np.full(pl.max() + 1, -1)
    first[pl[pl >= 0][::-1]] = np.flatnonzero(pl >= 0)[::-1]
    crank = label[first[cls]].astype(np.int64)
    R_oh = np.eye(10, dtype=np.float32)[crank]
    cls_of = np.full(pl.max() + 2, -1, np.int64)
    cls_of[cls] = np.arange(len(cls))
    kept = np.ones(len(cls), bool) if a.keep >= 1 else np.random.default_rng(1000 + a.seed).random(len(cls)) < a.keep
    allc = np.ones(len(cls), bool)

    def top2(e, mask, self_cls=None):
        nrm = np.linalg.norm(e, axis=1)
        ok = nrm > 1e-6
        c1 = np.zeros(len(e), np.float32)
        c2 = np.zeros(len(e), np.float32)
        r1 = np.zeros(len(e), np.int64)
        S = np.zeros((len(e), 24), np.float32)
        R = np.zeros((len(e), 18), np.float32) if a.rich else None
        log_k = float(np.log(max(int(mask.sum()), 2)))
        for i in range(0, len(e), 4096):
            x = e[i:i + 4096].astype(np.float32)
            sim = (x / np.maximum(nrm[i:i + 4096, None], 1e-6)) @ W.T
            sim[:, ~mask] = -9.0
            if self_cls is not None:
                sc = self_cls[i:i + 4096]
                j = np.flatnonzero(sc >= 0)
                sim[j, sc[j]] = -9.0
            ix = np.argpartition(-sim, 2, axis=1)[:, :2]
            sv = np.take_along_axis(sim, ix, 1)
            o = np.argsort(-sv, axis=1)
            ix, sv = np.take_along_axis(ix, o, 1), np.take_along_axis(sv, o, 1)
            c1[i:i + 4096], c2[i:i + 4096], r1[i:i + 4096] = sv[:, 0], sv[:, 1], crank[ix[:, 0]]
            if a.soft:
                kx = np.argpartition(-sim, 10, axis=1)[:, :10]
                kv = np.take_along_axis(sim, kx, 1)
                kr = crank[kx]
                cols = [kv.mean(1, keepdims=True), (kv.max(1) - kv.min(1))[:, None]]
                for tau in (0.02, 0.05):
                    w = np.exp((kv - kv.max(1, keepdims=True)) / tau)
                    w /= w.sum(1, keepdims=True)
                    h = np.zeros((len(x), 10), np.float32)
                    np.add.at(h, (np.repeat(np.arange(len(x)), 10), kr.ravel()), w.ravel())
                    cols += [h, (w * kr).sum(1, keepdims=True) / 9.0]
                S[i:i + 4096] = np.hstack(cols)
            if a.rich:
                m = sim.max(1, keepdims=True)
                wf = np.exp(np.clip((sim - m) * 30.0, -40.0, 0.0))
                wf /= np.maximum(wf.sum(1, keepdims=True), 1e-12)
                hf = wf @ R_oh
                h_mean = (hf * np.arange(10, dtype=np.float32)[None]).sum(1, keepdims=True) / 9.0
                r_ent = -(hf * np.log(np.maximum(hf, 1e-8))).sum(1, keepdims=True) / np.log(10.0)
                c_ent = -(wf * np.log(np.maximum(wf, 1e-12))).sum(1, keepdims=True) / log_k
                p1 = wf.max(1, keepdims=True)
                p5 = np.partition(wf, -5, axis=1)[:, -5:].sum(1, keepdims=True)
                ksort = np.sort(kv, axis=1)[:, ::-1]
                c1_c5 = (ksort[:, 0] - ksort[:, 4])[:, None]
                k_std = kv.std(1, keepdims=True)
                r_std = kr.astype(np.float32).std(1, keepdims=True) / 9.0
                R[i:i + 4096] = np.hstack([hf, h_mean, r_ent, c_ent, p1, p5, c1_c5, k_std, r_std])
        top2.S = S
        top2.R = R
        return c1, c2, r1, ok

    zh = np.load(f"{a.run}/pred_ho.npz")
    h1, _, _, _ = top2(zh["emb"], allc)
    eh = zh["emb"].astype(np.float32)
    hit = ((eh / np.maximum(np.linalg.norm(eh, axis=1, keepdims=True), 1e-6)) @ W.T).argmax(1) == cz["ho_lab"]
    edges = np.quantile(h1[hit], [0.35, 0.7])
    print(f"classes {len(cls)}, kept {kept.sum()}; held-out top-1 {hit.mean():.4f}; cosine edges {edges.round(3)}", flush=True)

    def feats(c1, c2, r1, ok):
        oh = np.eye(10, dtype=np.float32)[r1]
        X = np.hstack([c1[:, None], (c1 - c2)[:, None], oh, oh * (c1 >= edges[0])[:, None], oh * (c1 >= edges[1])[:, None]])
        if a.soft:
            X = np.hstack([X, top2.S])
        if a.rich:
            X = np.hstack([X, top2.R])
        X[~ok] = 0
        return X.astype(np.float16)

    def load(names, rows_wanted):
        zs = [np.load(f"{a.run}/pred_{n}.npz") for n in names]
        rows = np.concatenate([z["rows"] for z in zs])
        emb = np.concatenate([z["emb"] for z in zs])
        o = np.argsort(rows)
        i = o[np.searchsorted(rows[o], rows_wanted)]
        assert np.array_equal(rows[i], rows_wanted)
        return emb[i]

    zs = np.load(a.set)
    tr, te = zs["tr_rows"], zs["te_rows"]
    uval = np.unique(s["val_rows"])
    out = {}

    def report(name, c1, r1, ok, target=None):
        top = (c1 >= edges[1]) & ok
        msg = f"{name}: {len(c1)} games, usable {ok.mean():.3f}, cos>={edges[0]:.3f} {((c1 >= edges[0]) & ok).mean():.3f}, top bucket {top.mean():.3f}"
        if target is not None:
            msg += f", |matched - target| <= 1 there {(np.abs(r1 - target) <= 1)[top].mean():.3f} (exact {(r1 == target)[top].mean():.3f})"
        print(msg, flush=True)

    c1, c2, r1, ok = top2(load([f"trall_{a.side}_{j}" for j in range(8)], tr), kept, cls_of[pl[tr]])
    report("train", c1, r1, ok, label[tr])
    out["tr_E"] = feats(c1, c2, r1, ok)
    c1, c2, r1, ok = top2(load([f"valq_{a.side}"], uval), kept)
    report("val", c1, r1, ok, label[uval])
    out["val_E_f0"] = out["val_E_f1"] = feats(c1, c2, r1, ok)
    c1, c2, r1, ok = top2(load([f"test_{a.side}"], te), allc)
    for gid, name in ((2, "public"), (3, "private")):
        m = group[te] == gid
        report(name, c1[m], r1[m], ok[m])
    out["te_E_f0"] = out["te_E_f1"] = feats(c1, c2, r1, ok)
    np.savez(a.out, keep=a.keep, edges=edges, **out)
    print(f"wrote {a.out}: {out['tr_E'].shape}", flush=True)


if __name__ == "__main__":
    main()
