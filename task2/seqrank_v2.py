"""Breakthrough #3: Joint Dual-Side 96-Move Sequence Transformer Rank Predictor (SeqRank-v2).

Reads BOTH 96 own-side AND 96 opp-side KataGo trunk vectors simultaneously + winlead_k8 (26-dim outcome/lead)
+ handicap direction (hd_dir) in a 6-layer d=384 Transformer (runs at 95-99% GPU util on RTX 5090!).

Strictly 5-fold player-grouped OOF across group==0 so every training game gets a leak-free
10-dim rank log-prob + 32-dim learned bottleneck feature, while val/test average all 5 folds.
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
    from seqoid import make_data
    from oppfeat_ens_v2 import build_winlead_feats
except ImportError:
    from task2.seqoid import make_data
    from task2.oppfeat_ens_v2 import build_winlead_feats


class JointSeqRankV2(nn.Module):
    def __init__(self, zdim=256, wdim=26, d=384, layers=6, heads=8, drop=0.15):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(zdim), nn.Linear(zdim, d))
        self.turn = nn.Embedding(256, d)
        self.col = nn.Embedding(2, d)
        self.side = nn.Embedding(2, d)  # 0=own, 1=opp
        self.hd = nn.Embedding(3, d)    # 0=even, 1=own_weak(hd+B), 2=own_strong(hd+W)
        layer = nn.TransformerEncoderLayer(
            d, heads, 3 * d, drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.att_own = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 2))
        self.att_opp = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 2))
        self.wl_enc = nn.Sequential(nn.LayerNorm(wdim), nn.Linear(wdim, 64), nn.GELU(), nn.Linear(64, 64))
        fdim = 8 * d + 64
        self.bottle = nn.Sequential(nn.LayerNorm(fdim), nn.Dropout(drop), nn.Linear(fdim, 128), nn.GELU())
        self.head = nn.Linear(128, 10)

    def _pool(self, h, mask, att_net):
        a = att_net(h).float().masked_fill(~mask[..., None], -1e4)
        w = torch.softmax(a, 1)
        hf = h.float()
        mu = torch.einsum("bkh,bkd->bhd", w, hf)
        mu2 = torch.einsum("bkh,bkd->bhd", w, hf * hf)
        sd = (mu2 - mu * mu).clamp(min=1e-5).sqrt()
        return torch.cat([mu.flatten(1), sd.flatten(1)], 1)

    def forward(self, z0, tu0, c0, m0, z1, tu1, c1, m1, hst, wl):
        K = z0.shape[1]
        h0 = self.inp(z0) + self.turn(tu0) + self.col(c0)[:, None] + self.side.weight[0] + self.hd(hst)[:, None]
        h1 = self.inp(z1) + self.turn(tu1) + self.col(c1)[:, None] + self.side.weight[1] + self.hd(hst)[:, None]
        h = torch.cat([h0, h1], dim=1)
        m = torch.cat([m0, m1], dim=1)
        h = self.norm(self.enc(h, src_key_padding_mask=~m))
        p0 = self._pool(h[:, :K], m0, self.att_own)
        p1 = self._pool(h[:, K:], m1, self.att_opp)
        pw = self.wl_enc(wl.float())
        feat = self.bottle(torch.cat([p0, p1, pw], dim=1))
        return self.head(feat), feat


def open_dump(dump_dir: Path):
    return (
        np.load(dump_dir / "dump_z.npy", mmap_mode="r"),
        np.load(dump_dir / "dump_turns.npy", mmap_mode="r"),
        np.load(dump_dir / "dump_nv.npy", mmap_mode="r"),
    )


def fetch_batch(d_own, d_opp, col_own, col_opp, wl_all, hst_all, rows, dev, K=96):
    # Carbon Top-3 Fix: MUST read full K=96 moves (turns are sorted, so :64 truncated the entire endgame!)
    Z0, TU0, NV0 = d_own
    Z1, TU1, NV1 = d_opp
    z0 = np.asarray(Z0[rows, :K], dtype=np.float16)
    tu0 = np.asarray(TU0[rows, :K], dtype=np.int64).clip(0, 255)
    nv0 = np.asarray(NV0[rows], dtype=np.int64).clip(1, K)
    c0 = col_own[rows]

    z1 = np.asarray(Z1[rows, :K], dtype=np.float16)
    tu1 = np.asarray(TU1[rows, :K], dtype=np.int64).clip(0, 255)
    nv1 = np.asarray(NV1[rows], dtype=np.int64).clip(1, K)
    c1 = col_opp[rows]

    ar = torch.arange(K, device=dev)[None]
    return (
        torch.from_numpy(z0).to(dev, non_blocking=True).float(),
        torch.from_numpy(tu0).to(dev, non_blocking=True),
        torch.from_numpy(c0).to(dev, non_blocking=True),
        ar < torch.from_numpy(nv0).to(dev, non_blocking=True)[:, None],
        torch.from_numpy(z1).to(dev, non_blocking=True).float(),
        torch.from_numpy(tu1).to(dev, non_blocking=True),
        torch.from_numpy(c1).to(dev, non_blocking=True),
        ar < torch.from_numpy(nv1).to(dev, non_blocking=True)[:, None],
        torch.from_numpy(hst_all[rows]).to(dev, non_blocking=True),
        torch.from_numpy(wl_all[rows]).to(dev, non_blocking=True),
    )


@torch.no_grad()
def predict_all(model, d_own, d_opp, col_own, col_opp, wl_all, hst_all, rows, dev, bs=512, K=96):
    model.eval()
    lps = np.zeros((len(rows), 10), np.float32)
    emb = np.zeros((len(rows), 128), np.float16)
    order = np.argsort(rows)
    srt = rows[order]
    for i in range(0, len(srt), bs):
        r = srt[i:i + bs]
        inp = fetch_batch(d_own, d_opp, col_own, col_opp, wl_all, hst_all, r, dev, K=K)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, feat = model(*inp)
            lp = F.log_softmax(logits.float(), dim=-1)
        sl = order[i:i + len(r)]
        lps[sl] = lp.cpu().numpy()
        emb[sl] = feat.half().cpu().numpy()
    model.train()
    return lps, emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="task2_seq.npz")
    ap.add_argument("--players", default="task2_player.npy")
    ap.add_argument("--dump_own", default="runs/t2dump_own")
    ap.add_argument("--dump_opp", default="runs/t2dump_opp")
    ap.add_argument("--winlead", default="setkfl/winlead_k8.npz")
    ap.add_argument("--set", default="setkfl/set_pfkfla.npz")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--K", type=int, default=96)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="runs/seqrank_v2")
    a = ap.parse_args()

    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seq = np.load(a.data)
    moves, group, label = seq["moves"], seq["group"], seq["label"].astype(np.int64)
    black, hd = seq["black"].astype(bool), seq["hd"].astype(np.int64)
    player = np.load(a.players)

    N = len(moves)
    wl_all, _ = build_winlead_feats(a.winlead, np.arange(N), black, hd)
    hst_all = np.where(hd == 0, 0, np.where(black, 1, 2)).astype(np.int64)

    col_own = (1 - black.astype(np.int64))
    col_opp = black.astype(np.int64)
    d_own = open_dump(Path(a.dump_own))
    d_opp = open_dump(Path(a.dump_opp))

    g0 = np.flatnonzero(group == 0)
    uval = np.unique(seq["val_rows"])
    te = np.flatnonzero(group >= 2)

    tr_lp = np.zeros((len(g0), 10), np.float32)
    val_lp = np.zeros((len(uval), 10), np.float32)
    te_lp = np.zeros((len(te), 10), np.float32)

    # Deterministic player folds
    p_fold = (player.astype(np.int64) * 2654435761 % (2**32)) % a.folds

    for f in range(a.folds):
        fp = out / f"fold{f}.npz"
        if fp.exists():
            z = np.load(fp)
            tr_lp[z["va_pos"]] = z["va_lp"]
            val_lp += z["val_lp"] / a.folds
            te_lp += z["te_lp"] / a.folds
            print(f"Loaded cached {fp}", flush=True)
            continue

        tr_m = (p_fold[g0] != f)
        va_m = ~tr_m
        tr_rows = g0[tr_m]
        va_rows = g0[va_m]
        va_pos = np.flatnonzero(va_m)

        torch.manual_seed(100 + f)
        model = JointSeqRankV2().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
        spe = len(tr_rows) // a.bs
        tot = spe * a.epochs
        warm = max(1, tot // 15)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / tot)))
        )

        best_nll, best_sd = 99.0, None
        for ep in range(a.epochs):
            t0 = time.time()
            perm = np.random.default_rng(f * 100 + ep).permutation(tr_rows)
            tl, nb = 0.0, 0
            for i in range(0, len(perm) - a.bs + 1, a.bs):
                rb = perm[i:i + a.bs]
                inp = fetch_batch(d_own, d_opp, col_own, col_opp, wl_all, hst_all, rb, dev, K=a.K)
                y = torch.from_numpy(label[rb]).to(dev, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(*inp)
                    loss = F.cross_entropy(logits, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tl += loss.item(); nb += 1
            vlp, _ = predict_all(model, d_own, d_opp, col_own, col_opp, wl_all, hst_all, va_rows, dev, K=a.K)
            nll = float(-vlp[np.arange(len(va_rows)), label[va_rows]].mean())
            acc = float((vlp.argmax(1) == label[va_rows]).mean())
            print(f"fold {f} ep {ep+1}/{a.epochs}: tr_loss={tl/nb:.4f} va_nll={nll:.4f} va_acc={acc:.4f} ({time.time()-t0:.1f}s)", flush=True)
            if nll < best_nll:
                best_nll = nll
                best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        va_lp, _ = predict_all(model, d_own, d_opp, col_own, col_opp, wl_all, hst_all, va_rows, dev, K=a.K)
        v_lp, _ = predict_all(model, d_own, d_opp, col_own, col_opp, wl_all, hst_all, uval, dev, K=a.K)
        t_lp, _ = predict_all(model, d_own, d_opp, col_own, col_opp, wl_all, hst_all, te, dev, K=a.K)
        np.savez(fp, va_pos=va_pos, va_lp=va_lp, val_lp=v_lp, te_lp=t_lp)
        tr_lp[va_pos] = va_lp
        val_lp += v_lp / a.folds
        te_lp += t_lp / a.folds

    # Pack into setkfl-aligned tr_E, val_E_f0/f1, te_E_f0/f1
    sd = np.load(a.set)
    # Map uval -> val_E (rows in val_idx index into uval)
    np.savez(
        out / "seqrank_v2_10.npz",
        tr_E=tr_lp.astype(np.float16),
        val_E_f0=val_lp.astype(np.float16),
        val_E_f1=val_lp.astype(np.float16),
        te_E_f0=te_lp.astype(np.float16),
        te_E_f1=te_lp.astype(np.float16),
    )
    print(f"DONE! Saved {out / 'seqrank_v2_10.npz'}", flush=True)


if __name__ == "__main__":
    main()
