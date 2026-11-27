"""4th Orthogonal Opponent-ID Backbone for Task 2: 256-Move Coordinate-Sequence Transformer (t2_embed2.py).

Why: ALL existing SeqAgg models (kgid1, kgid_foxpol, oppid_g) were trained with --no_tok, so they are
100% BLIND to exact board coordinates (opening repertoire, star-point vs komoku, 3-3 invasion habits,
corner joseki coordinates). This 6-layer d=384 Transformer reads ALL 256 move coordinates + turn +
hd + color + own/opp move parity directly from task2_seq.npz (0 dump time, ~25 min at 98% GPU util!).

Outputs exact seqoid-compatible classes.npz + pred_{ho,valq_own,valq_opp,test_own,test_opp,valall_own,trall_own_*,trall_opp_*}.npz!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from seqoid import make_gallery
except ImportError:
    from task2.seqoid import make_gallery

N_TOK, PAD = 363, 362


class CoordEncoder(nn.Module):
    def __init__(self, seq_len=256, d=384, layers=6, heads=8, ff=1536, out=256, drop=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.tok = nn.Embedding(N_TOK, d, padding_idx=PAD)
        self.pos = nn.Embedding(seq_len, d)
        self.hd = nn.Embedding(2, d)
        self.own = nn.Embedding(2, d)
        self.mine = nn.Embedding(2, d)
        layer = nn.TransformerEncoderLayer(
            d, heads, ff, drop, batch_first=True, norm_first=True, activation="gelu"
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 2))
        self.head = nn.Linear(4 * d, out)

    def forward(self, x, hd, own):
        B, T = x.shape
        pad = x == PAD
        parity = torch.arange(T, device=x.device)[None] % 2  # 0 = black's move
        is_mine = (parity == own[:, None])
        h = (self.tok(x) + self.pos.weight[:T] + self.hd(hd)[:, None]
             + self.own(own)[:, None] + self.mine(is_mine.long()))
        h = self.norm(self.enc(h, src_key_padding_mask=pad))
        keep = (~pad) & is_mine
        # Fallback if a game has 0 own moves in prefix
        empty = ~keep.any(1)
        if empty.any():
            keep[empty] = ~pad[empty]
        a = self.att(h).float().masked_fill(~keep[..., None], -1e4)
        w = torch.softmax(a, 1)  # [B, T, 2]
        hf = h.float()
        mu = torch.einsum("bth,btd->bhd", w, hf)
        mu2 = torch.einsum("bth,btd->bhd", w, hf * hf)
        sd = (mu2 - mu * mu).clamp(min=1e-5).sqrt()
        return F.normalize(self.head(torch.cat([mu.flatten(1), sd.flatten(1)], 1)), dim=-1)


class CosFace(nn.Module):
    def __init__(self, dim, n_classes, s=30.0, m=0.30):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, z, y):
        cos = z @ F.normalize(self.W, dim=-1).T
        logits = cos.clone()
        logits[torch.arange(len(y), device=y.device), y] -= self.m
        return F.cross_entropy(logits * self.s, y), (cos.argmax(1) == y).float().mean()


def prep_moves(moves_arr, rows, seq_len=256):
    # moves_arr: [N, L] uint16/int16; pad/invalid (>=362 or <0) -> PAD=362
    m = np.asarray(moves_arr[rows, :seq_len], dtype=np.int64)
    m = np.where((m >= 0) & (m < 362), m, PAD)
    return m


@torch.no_grad()
def embed_rows(model, moves, hd_arr, col_arr, rows, dev, bs=512, seq_len=256):
    model.eval()
    out = np.zeros((len(rows), 256), np.float32)
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        x = torch.from_numpy(prep_moves(moves, r, seq_len)).to(dev, non_blocking=True)
        h = torch.from_numpy(hd_arr[r]).to(dev, non_blocking=True)
        c = torch.from_numpy(col_arr[r]).to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model(x, h, c)
        out[i:i + len(r)] = e.float().cpu().numpy()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="task2_seq.npz")
    ap.add_argument("--players", default="task2_player.npy")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=384)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--margin", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/t2_embed2_m03")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(a.data)
    moves, group = d["moves"], d["group"]
    hd_arr = (d["hd"].astype(np.int64) > 0).astype(np.int64)
    black = d["black"].astype(bool)
    own_col = (1 - black.astype(np.int64))
    opp_col = black.astype(np.int64)
    uval = np.unique(d["val_rows"])
    player = np.load(a.players)

    cls_players, cls_of, lab, train_rows, ho = make_gallery(group, player, no_val=False, min_games=4, ho_min=6)
    n_cls = len(cls_players)
    print(f"t2_embed2: train={len(train_rows)} n_cls={n_cls} ho={len(ho)}", flush=True)

    model = CoordEncoder(seq_len=a.seq_len, d=a.d, layers=a.layers).to(dev)
    head = CosFace(256, n_cls, m=a.margin).to(dev)

    if not (out / "train_done.json").exists():
        opt = torch.optim.AdamW([
            {"params": model.parameters(), "lr": 4e-4, "weight_decay": 0.05},
            {"params": head.parameters(), "lr": 1.5e-3, "weight_decay": 0.0},
        ])
        spe = len(train_rows) // a.bs
        tot = spe * a.epochs
        warm = max(1, tot // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / tot)))
        )
        best_ho = -1.0
        for ep in range(a.epochs):
            t0 = time.time()
            perm = np.random.default_rng(a.seed * 100 + ep).permutation(train_rows)
            tl, ta, nb = 0.0, 0.0, 0
            for i in range(0, len(perm) - a.bs + 1, a.bs):
                r = perm[i:i + a.bs]
                x = torch.from_numpy(prep_moves(moves, r, a.seq_len)).to(dev, non_blocking=True)
                h = torch.from_numpy(hd_arr[r]).to(dev, non_blocking=True)
                c = torch.from_numpy(own_col[r]).to(dev, non_blocking=True)
                y = torch.from_numpy(lab[r]).to(dev, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    emb = model(x, h, c)
                    loss, acc = head(emb, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tl += loss.item(); ta += acc.item(); nb += 1
            he = embed_rows(model, moves, hd_arr, own_col, ho, dev, seq_len=a.seq_len)
            W = F.normalize(head.W.detach().float(), dim=-1).cpu().numpy()
            top1 = float(((he @ W.T).argmax(1) == lab[ho]).mean())
            print(f"ep {ep+1}/{a.epochs}: loss={tl/nb:.4f} tr_acc={ta/nb:.4f} ho_top1={top1:.4f} ({time.time()-t0:.1f}s)", flush=True)
            if top1 > best_ho:
                best_ho = top1
                torch.save({"model": model.state_dict(), "head": head.state_dict(), "ho_top1": best_ho,
                            "cls_players": cls_players, "args": vars(a)}, out / "best.pt")
        (out / "train_done.json").write_text(json.dumps({"best_ho": best_ho}))

    sd = torch.load(out / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(sd["model"])
    W = F.normalize(sd["head"]["W"].float(), dim=-1).cpu().numpy()
    np.savez(out / "classes.npz", W=W, cls_players=cls_players, ho=ho, ho_lab=lab[ho], s=30.0, step=0, no_val=False)

    g0 = np.flatnonzero(group == 0)
    g1 = np.flatnonzero(group == 1)
    te = np.flatnonzero(group >= 2)
    sets = [
        ("ho", ho, own_col), ("valq_own", uval, own_col), ("test_own", te, own_col), ("valall_own", g1, own_col),
        ("valq_opp", uval, opp_col), ("test_opp", te, opp_col),
    ]
    sets += [(f"trall_own_{j}", part, own_col) for j, part in enumerate(np.array_split(g0, 8))]
    sets += [(f"trall_opp_{j}", part, opp_col) for j, part in enumerate(np.array_split(g0, 8))]
    for name, r, col in sets:
        p = out / f"pred_{name}.npz"
        if p.exists():
            continue
        t = time.time()
        e = embed_rows(model, moves, hd_arr, col, r, dev, bs=512, seq_len=a.seq_len)
        np.savez(out / f"tmp_{name}.npz", rows=r, emb=e.astype(np.float16))
        os.replace(out / f"tmp_{name}.npz", p)
        print(f"embed {name}: {len(r)} rows ({time.time()-t:.1f}s)", flush=True)
    print("t2_embed2 ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
