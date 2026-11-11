"""End-to-end question model on per-move rank evidence (Task 2).

The set model (``setmodel.py``) sees each game only through ``polfeat``'s 160 phase means of the
rank policies' per-move log probs. Here those per-move log probs themselves go in: for every move
of every game in a question, log p(played move | rank) under the target-player policy (pf) and the
opponent policy (po), 20 numbers, plus the move number. A shared move MLP (optionally a temporal
conv over the moves), then per side (target player / opponent) attention pooling over the game's
moves gives a game vector; it is appended to the game's set-model features and the SplitNet
streams pool over games as before. Everything above the frozen policies trains on the question
loss, so the model learns which moves carry rank information instead of using phase means.

Training games use the out-of-fold policies (fold 0 rows scored by pf1/po1 and vice versa, as in
``setdata``); validation / test questions are run with each fold's policies and log-probs averaged.

    python seqset.py --data set_pol.npz --emb set_emb.npz --out runs/e2e_s0 --seed 0   # GPU box
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from setmodel import SIZES, Prep, decide, score, stream_cols
except ImportError:  # run as task2.seqset
    from .setmodel import SIZES, Prep, decide, score, stream_cols

N_TB = 24  # move-number buckets of 16


class Moves:
    """Per-move log probs of both folds' pf + po policies on the GPU, plus a game table."""

    def __init__(self, pf, po, dev):
        starts, lens, blacks, rows, M, T, base = [], [], [], [], [], [], 0
        for k in (0, 1):
            a, b = np.load(pf.format(k)), np.load(po.format(k))
            assert (a["rows"] == b["rows"]).all() and (a["offsets"] == b["offsets"]).all()
            off = a["offsets"]
            starts.append(off[:-1] + base)
            lens.append(np.diff(off))
            blacks.append(a["black"].astype(bool))
            rows.append(a["rows"])
            M.append(torch.from_numpy(np.concatenate([a["logp"], b["logp"]], 1)).to(dev))
            T.append(torch.from_numpy(a["turn"].astype(np.int16)).to(dev))
            base += off[-1]
            print(f"fold {k}: {len(off) - 1} games, {off[-1]} moves", flush=True)
        self.M, self.T = torch.cat(M), torch.cat(T)
        del M, T
        self.start = torch.from_numpy(np.concatenate(starts)).to(dev)
        self.len = torch.from_numpy(np.concatenate(lens)).to(dev)
        self.black = torch.from_numpy(np.concatenate(blacks)).to(dev)
        self.rows = rows
        self.n0 = len(rows[0])
        self.dev = dev

    def gid(self, rows, k):
        """Game-table ids of seq rows under fold k's policies (-1 where not scored)."""
        r = self.rows[k]
        s = np.argsort(r)
        p = np.clip(np.searchsorted(r[s], rows), 0, len(r) - 1)
        ok = r[s][p] == rows
        return np.where(ok, s[p] + (self.n0 if k else 0), -1)

    def gather(self, g):
        """g: LongTensor [G] game ids -> L [G, T, 20] float, turn [G, T], valid [G, T], black [G]."""
        ln = self.len[g]
        t = torch.arange(int(ln.max()), device=self.dev)
        valid = t[None] < ln[:, None]
        idx = torch.where(valid, self.start[g][:, None] + t[None], 0)
        return self.M[idx].float(), self.T[idx].long(), valid, self.black[g]


class MoveEnc(nn.Module):
    def __init__(self, dm=64, dg=32, heads=4, conv=0, drop=0.1):
        super().__init__()
        self.tb = nn.Embedding(N_TB, 16)
        self.side = nn.Embedding(2, 16)
        self.mlp = nn.Sequential(nn.Linear(22 + 16, dm), nn.GELU(), nn.Linear(dm, dm), nn.GELU())
        self.conv = nn.Conv1d(dm, dm, conv, padding=conv // 2) if conv else None
        self.att = nn.ModuleList(nn.Linear(dm, heads) for _ in range(2))
        self.out = nn.ModuleList(nn.Sequential(nn.Dropout(drop), nn.Linear(dm * (heads + 1), dg), nn.GELU(),
                                               nn.LayerNorm(dg)) for _ in range(2))

    def forward(self, L, turn, valid, black):
        x = []
        for k in (0, 1):  # pf, po: mean log prob over ranks and the rank profile around it
            l = L[..., 10 * k:10 * k + 10].clamp(min=-20)
            m = l.mean(-1, keepdim=True)
            x += [l - m, m / 5]
        own = ((turn % 2 == 0) == black[:, None])
        h = self.mlp(torch.cat(x + [self.tb((turn // 16).clamp(max=N_TB - 1))], -1)) + 0  # [G, T, dm]
        h = h + F.pad(self.side(own.long()), (0, h.shape[-1] - 16))
        if self.conv is not None:
            h = h + F.gelu(self.conv(h.transpose(1, 2)).transpose(1, 2))
        outs = []
        for s, mask in enumerate((valid & own, valid & ~own)):
            a = self.att[s](h).masked_fill(~mask[..., None], -1e4)
            w = torch.softmax(a, 1) * mask[..., None]
            pooled = torch.einsum("gth,gtd->ghd", w, h).flatten(1)
            mf = mask[..., None].float()
            mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1)
            outs.append(self.out[s](torch.cat([pooled, mean], -1)))
        return outs  # own, opp game vectors [G, dg]


class E2ENet(nn.Module):
    def __init__(self, cols, d=128, drop=0.3, dm=64, dg=32, heads=4, conv=0):
        super().__init__()
        self.cols = [torch.as_tensor(c) for c in cols]
        self.menc = MoveEnc(dm, dg, heads, conv)
        self.encs = nn.ModuleList(nn.Sequential(nn.Linear(len(c) + dg, d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(drop),
                                                nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d)) for c in cols)
        self.head = nn.Sequential(nn.LayerNorm(d * len(cols)), nn.Dropout(drop), nn.Linear(d * len(cols), 10))

    def forward(self, x, mask, gid, moves):
        B, N = mask.shape
        g = gid[mask]
        vecs = self.menc(*moves.gather(g))
        m = mask.unsqueeze(-1).float()
        pooled = []
        for enc, c, v in zip(self.encs, self.cols, vecs):
            gv = torch.zeros(B, N, v.shape[-1], device=x.device, dtype=v.dtype)
            gv[mask] = v
            h = enc(torch.cat([x[..., c.to(x.device)], gv], -1))
            pooled.append((h * m).sum(1) / m.sum(1))
        return self.head(torch.cat(pooled, -1))


def pack(X, G, groups, n_max=20):
    out = np.zeros((len(groups), n_max, X.shape[1]), np.float32)
    gid = np.full((len(groups), n_max), -1, np.int64)
    mask = np.zeros((len(groups), n_max), bool)
    for i, g in enumerate(groups):
        out[i, :len(g)] = X[g]
        gid[i, :len(g)] = G[g]
        mask[i, :len(g)] = True
    return out, mask, gid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="set_pol.npz")
    ap.add_argument("--emb", default="set_emb.npz")
    ap.add_argument("--seq", default="task2_seq.npz")
    ap.add_argument("--pf", default="runs/pf{}/moves.npz")
    ap.add_argument("--po", default="runs/po{}/moves.npz")
    ap.add_argument("--out", default="runs/e2e")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--dm", type=int, default=64)
    ap.add_argument("--dg", type=int, default=32)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--conv", type=int, default=0, help="temporal conv kernel over the moves (0 = none)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    z = dict(np.load(a.data))
    n_pol = int(z.pop("n_pol", 1))
    cols = (list(z.pop("own_cols")), list(z.pop("opp_cols"))) if "own_cols" in z else None
    if a.emb:
        e = np.load(a.emb)
        for k, ek in [("tr_X", "tr_E")] + [(f"{s}_X_f{f}", f"{s}_E_f{f}") for s in ("val", "te") for f in (0, 1)]:
            z[k] = np.concatenate([z[k], e[ek]], 1)
    mv = Moves(a.pf, a.po, dev)
    g1 = mv.gid(z["tr_rows"], 1)
    tr_gid = np.where(g1 >= 0, g1, mv.gid(z["tr_rows"], 0))
    assert (tr_gid >= 0).all()
    uval = np.unique(np.load(a.seq)["val_rows"])
    assert len(uval) == len(z["val_X_f0"])
    val_gid = [mv.gid(uval, k) for k in (0, 1)]
    te_gid = [mv.gid(z["te_rows"], k) for k in (0, 1)]
    assert all((x >= 0).all() for x in val_gid + te_gid)

    prep = Prep(z["tr_X"])
    Xtr = prep(z["tr_X"])
    ytr, key = z["tr_y"].astype(np.int64), z["tr_key"]
    order = np.argsort(key, kind="stable")
    starts = np.searchsorted(key[order], np.arange(key.max() + 2))
    cnt = np.diff(starts)
    key_rank = np.zeros(len(cnt), int)
    key_rank[key[order]] = ytr[order]
    by_rank = [np.flatnonzero((key_rank == r) & (cnt >= 5)) for r in range(10)]

    def sample(B):
        groups, y = [], []
        for r in rng.integers(0, 10, B):
            k = by_rank[r][rng.integers(len(by_rank[r]))]
            n = rng.choice(SIZES[SIZES <= cnt[k]])
            groups.append(order[starts[k] + rng.choice(cnt[k], n, replace=False)])
            y.append(r)
        return groups, np.array(y)

    vo, vi = z["val_owner"], z["val_idx"]
    vgroups = [vi[vo == q] for q in range(len(z["val_truth"]))]
    vt = z["val_truth"].astype(int)
    vpack = [pack(prep(z[f"val_X_f{f}"]), val_gid[f], vgroups) for f in (0, 1)]

    model = E2ENet(stream_cols(z["tr_X"].shape[1], n_pol, cols), a.d, a.drop, a.dm, a.dg, a.heads, a.conv).to(dev)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps, pct_start=0.05)

    def run(x, m, g):
        with torch.autocast("cuda", torch.bfloat16):
            return model(torch.from_numpy(x).to(dev), torch.from_numpy(m).to(dev),
                         torch.from_numpy(g).to(dev), mv).float()

    @torch.no_grad()
    def predict(packs, bs=256):
        model.eval()
        lp = 0
        for x, m, g in packs:
            lp = lp + np.concatenate([F.log_softmax(run(x[i:i + bs], m[i:i + bs], g[i:i + bs]), -1).cpu().numpy()
                                      for i in range(0, len(x), bs)])
        model.train()
        return lp / len(packs)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log, best = [], -1
    for ep in range(a.epochs):
        t0, tl, ta = time.time(), 0.0, 0.0
        for _ in range(a.steps):
            groups, y = sample(a.batch)
            x, m, g = pack(Xtr, tr_gid, groups)
            logits = run(x, m, g)
            yt = torch.from_numpy(y).to(dev)
            loss = F.cross_entropy(logits, yt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
            ta += (logits.argmax(1) == yt).float().mean().item()
        lp = predict(vpack)
        pred = decide(np.exp(lp))
        sc = score(pred, vt)
        rec = {"epoch": ep + 1, "sec": round(time.time() - t0), "loss": round(tl / a.steps, 4),
               "train_acc": round(ta / a.steps, 4), "val_nll": round(float(-lp[np.arange(len(vt)), vt].mean()), 4),
               "val_score": round(float(sc.mean()), 4), "val_exact": round(float((pred == vt).mean()), 4),
               "by_size": {int(n): round(float(sc[z["val_sizes"] == n].mean()), 3) for n in SIZES}}
        print(json.dumps(rec), flush=True)
        log.append(rec)
        if rec["val_score"] > best:
            best = rec["val_score"]
            torch.save(model.state_dict(), out / "best.pt")
            best_val_lp = lp
    (out / "log.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))

    model.load_state_dict(torch.load(out / "best.pt"))
    te_owner, te_group = z["te_owner"], z["te_group"]
    res = {"val_logp": best_val_lp.astype(np.float32)}
    for gidx, name in ((2, "public"), (3, "private")):
        idx = np.flatnonzero(te_group == gidx)
        groups = [idx[te_owner[idx] == q] for q in range(te_owner[idx].max() + 1)]
        res[f"{name}_logp"] = predict([pack(prep(z[f"te_X_f{f}"]), te_gid[f], groups) for f in (0, 1)]).astype(np.float32)
    np.savez(out / "pred.npz", **res)
    print(f"done; best val score {best}", flush=True)


if __name__ == "__main__":
    main()
