"""Task 1 per-game style embedding with KataGo per-move rank log-probs as extra input (GPU box).

    python embed3.py --data task1v2_seq.npz --kg kgseq_*.npz --out runs/v3a [--epochs 20]

Same as ``embed2.py`` (own-colour / own-move embeddings, CosFace over half-A players, eval2 folds
scored each epoch) plus, at every move, log p(move | rank 1..10) from the Task 2 fine-tuned KataGo
rank model (own heads at the row player's moves, opponent heads at the opponent's; each game scored
by the cross-fitted kfl0/kfl1 model that never saw its player -- see ``kgcompact.py``). The 10
values and the same minus their mean go through a linear layer added to the move token.
Only rows with KataGo scores are used (half A, eval players, added test set).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_TOK, PAD = 363, 362
RANK_W = np.exp(-np.arange(5))


class Encoder(nn.Module):
    def __init__(self, seq_len=256, d=256, layers=6, heads=8, ff=1024, out=256, drop=0.1, pool="all"):
        super().__init__()
        self.pool = pool  # "all": mean over every move token; "own": only the row player's moves
        self.tok = nn.Embedding(N_TOK, d, padding_idx=PAD)
        self.pos = nn.Embedding(seq_len, d)
        self.hd = nn.Embedding(2, d)
        self.own = nn.Embedding(2, d)
        self.mine = nn.Embedding(2, d)
        self.kgp = nn.Linear(20, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, out)

    def forward(self, x, hd, own, kg):
        pad = x == PAD
        parity = torch.arange(x.shape[1], device=x.device)[None] % 2  # 0 = black's move
        h = (self.tok(x) + self.pos.weight[: x.shape[1]] + self.hd(hd)[:, None] + self.own(own)[:, None]
             + self.mine((parity == own[:, None]).long()))
        L = kg.float().clamp(min=-15) / 5
        h = h + self.kgp(torch.cat([L, L - L.mean(-1, keepdim=True)], -1)) * (~pad).unsqueeze(-1)
        h = self.norm(self.enc(h, src_key_padding_mask=pad))
        keep = ~pad
        if self.pool == "own":  # opponent moves stay as context but are not pooled
            keep = keep & (parity == own[:, None])
        keep = keep.unsqueeze(-1).float()
        h = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        return F.normalize(self.head(h), dim=-1)


class CosFace(nn.Module):
    def __init__(self, dim, n_classes, s=30.0, m=0.2):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, z, y):
        cos = z @ F.normalize(self.W, dim=-1).T
        logits = self.s * (cos - self.m * F.one_hot(y, cos.shape[1]))
        return F.cross_entropy(logits, y), (cos.argmax(1) == y).float().mean()


# ---------------------------------------------------------------- evaluation

def fold_scores(E: np.ndarray, d: dict, f: int) -> np.ndarray:
    """E: embeddings for all rows (float32). -> cosine matrix [questions, candidates]."""
    def means(rows, owner):
        n = owner.max() + 1
        out = np.zeros((n, E.shape[1]))
        np.add.at(out, owner, E[rows])
        return out / np.bincount(owner)[:, None]
    C = means(d[f"fold{f}_cand"], d[f"fold{f}_cand_owner"])
    Q = means(d[f"fold{f}_query"], d[f"fold{f}_query_owner"])
    center = E[d[f"fold{f}_cand"]].mean(0)
    C, Q = C - center, Q - center
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return Q @ C.T


def metric(S, truth, sizes):
    top = np.argsort(-S, 1)[:, :5]
    s = ((top == truth[:, None]) * RANK_W).sum(1)
    out = {"score": float(s.mean())}
    for n in np.unique(sizes):
        out[f"@{n}"] = float(s[sizes == n].mean())
    return out


@torch.no_grad()
def embed_rows(model, moves, hd, own, kgs, rows, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(moves[r].long(), hd[r].long(), own[r].long(), kgs(r)).float().cpu())
    model.train()
    return torch.cat(out).numpy()


# ---------------------------------------------------------------- training

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kg", nargs="+", required=True, help="kgcompact outputs (erow, kg [n,256,10])")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--trunc_p", type=float, default=0.3, help="prob. of truncating a training game")
    ap.add_argument("--use_eval", action="store_true", help="also train on eval players (final model)")
    ap.add_argument("--use_b", action="store_true", help="also train on half-B players (then half-B rows are seen)")
    ap.add_argument("--use_cand", action="store_true",
                    help="also train on candidate games (eval folds unless --use_eval, and the added test set)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", choices=["all", "own"], default="all", help="pool every move or only own moves")
    ap.add_argument("--exclude_rows", help="npy of seq rows never used for training (held-out dev players)")
    ap.add_argument("--flip_own", action="store_true",
                    help="with --ckpt: embed every row as if the opponent were the row player (opponent-side embedding)")
    ap.add_argument("--ckpt", help="skip training: embed eval/test/scored half-B rows with this best.pt")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = dict(np.load(a.data))
    dev = "cuda"
    moves = torch.from_numpy(d["moves"][:, : a.seq].astype(np.int16)).to(dev)
    hd = torch.from_numpy(d["hd"].clip(0, 1)).to(dev)
    own = torch.from_numpy(d["own"]).to(dev)
    kgi = np.full(len(d["group"]), -1, np.int64)
    parts, n0 = [], 0
    for f in a.kg:
        z = np.load(f)
        kgi[z["erow"]] = n0 + np.arange(len(z["erow"]))
        parts.append(torch.from_numpy(z["kg"][:, : a.seq]))
        n0 += len(z["erow"])
    kg_all = torch.cat(parts).to(dev)
    del parts
    kgi_t = torch.from_numpy(kgi).to(dev)
    kgs = lambda r: kg_all[kgi_t[r]]
    has = kgi >= 0
    print(f"KataGo rows {n0}", flush=True)
    label = d["label"].copy()
    group = d["group"]
    n_classes = int(d["n_classes"])
    for flag, gid in ((a.use_b, 2), (a.use_eval, 1)):  # give these players their own classes
        if not flag:
            continue
        ev = np.flatnonzero(group == gid)
        _, inv = np.unique(d["player"][ev], return_inverse=True)
        label[ev] = n_classes + inv
        n_classes += inv.max() + 1
    if a.use_cand:  # support-set classes: each eval-fold / test candidate's 10 games (never query games)
        for f in range(2):
            if not a.use_eval:
                label[d[f"fold{f}_cand"]] = n_classes + d[f"fold{f}_cand_owner"]
                n_classes += int(d[f"fold{f}_cand_owner"].max()) + 1
        for gid in (3, 5):  # pub2 / priv2 candidates: 10 contiguous rows each
            rows = np.flatnonzero(group == gid)
            label[rows] = n_classes + (rows - rows[0]) // 10
            n_classes += len(rows) // 10
    label[~has] = -1
    if a.exclude_rows:  # held-out players (e.g. a clean half-B dev pool): never trained on
        label[np.load(a.exclude_rows)] = -1
    train_rows = np.flatnonzero(label >= 0)
    y_all = torch.from_numpy(label.astype(np.int64)).to(dev)
    eval_rows = np.flatnonzero(group == 1)
    assert has[eval_rows].all()
    test_rows = np.flatnonzero((group >= 2) & has)  # added test set (+ any scored half-B rows)
    print(f"train games {len(train_rows)} classes {n_classes}; eval rows {len(eval_rows)}; test rows {len(test_rows)}",
          flush=True)

    model = Encoder(a.seq, a.d, a.layers, a.d // 32, a.d * 4, pool=a.pool).to(dev)
    if a.ckpt:  # embed only: eval + test + every KataGo-scored half-B row with an existing model
        ck = torch.load(a.ckpt)
        model.load_state_dict(ck["model"])
        rows = np.concatenate([eval_rows, test_rows])
        emb = embed_rows(model, moves, hd, 1 - own if a.flip_own else own, kgs, rows)
        np.savez_compressed(out / "emb.npz", rows=rows, emb=emb.astype(np.float16), epoch=ck["epoch"])
        print(f"embedded {len(rows)} rows with {a.ckpt} (epoch {ck['epoch']}); wrote {out / 'emb.npz'}", flush=True)
        return
    head = CosFace(256, n_classes, m=a.margin).to(dev)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
    steps_per_epoch = len(train_rows) // a.bs
    total = steps_per_epoch * a.epochs
    warm = min(1000, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, {total} steps", flush=True)

    best, log = -1, []
    tr = torch.from_numpy(train_rows).to(dev)
    for ep in range(a.epochs):
        t0 = time.time()
        perm = tr[torch.randperm(len(tr), device=dev)]
        tl = ta = 0.0
        for i in range(steps_per_epoch):
            r = perm[i * a.bs:(i + 1) * a.bs]
            x = moves[r].long()
            if a.trunc_p > 0:  # random truncation: keep the first k moves
                cut = torch.randint(40, a.seq + 1, (len(r), 1), device=dev)
                do = torch.rand(len(r), 1, device=dev) < a.trunc_p
                pos = torch.arange(a.seq, device=dev)[None]
                x = torch.where(do & (pos >= cut), torch.full_like(x, PAD), x)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(x, hd[r].long(), own[r].long(), kgs(r))
            loss, acc = head(z.float(), y_all[r])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tl += loss.item() if i % 50 == 0 else 0
            ta += acc.item() if i % 50 == 0 else 0
        n_log = (steps_per_epoch + 49) // 50
        rec = {"epoch": ep + 1, "loss": tl / n_log, "train_acc": ta / n_log, "sec": round(time.time() - t0)}
        if not a.use_eval:
            Eall = np.zeros((len(group), 256), np.float32)
            Eall[eval_rows] = embed_rows(model, moves, hd, own, kgs, eval_rows)
            for f in range(2):
                S = fold_scores(Eall, d, f)
                truth, sizes = d[f"fold{f}_truth"], d[f"fold{f}_sizes"]
                rec[f"f{f}"] = metric(S, truth, sizes)
            rec["score"] = float(np.mean([rec[f"f{f}"]["score"] for f in range(2)]))
        else:
            rec["score"] = ep  # no held-out metric; keep the last epoch
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["score"] > best:
            best = rec["score"]
            torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep + 1}, out / "best.pt")
    (out / "log.json").write_text(json.dumps(log, indent=1))

    ck = torch.load(out / "best.pt")
    model.load_state_dict(ck["model"])
    rows = np.concatenate([eval_rows, test_rows])
    emb = embed_rows(model, moves, hd, own, kgs, rows)
    np.savez_compressed(out / "emb.npz", rows=rows, emb=emb.astype(np.float16), epoch=ck["epoch"])
    print(f"best epoch {ck['epoch']} score {best:.4f}; wrote {out / 'emb.npz'}", flush=True)


if __name__ == "__main__":
    main()
