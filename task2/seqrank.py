"""E-157: Direct per-game Rank Predictor (SeqAgg-Rank) over K=96 KataGo position vectors!

    python seqrank.py --dump_own runs/t2dump_own --dump_opp runs/t2dump_opp --out runs/seqrank

Why: kgft only scores the single played move under a 10-rank policy head. Here a 4-layer Transformer
with attentive statistics pooling reads all 96 per-position KataGo trunk vectors (own side and opp side
separately) and directly predicts the 10-class player rank.
Trained 2-fold out-of-fold by player ID (player % 2) on group==0 so every training game gets a strictly
out-of-fold 20-dim (10 own + 10 opp) rank log-prob feature for SplitNet, while val/test average both folds.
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
    from seqoid import make_data, to_dev_t2
    from seqagg import Loader
except ImportError:
    from task2.seqoid import make_data, to_dev_t2
    from task1.seqagg import Loader


class SeqRankNet(nn.Module):
    def __init__(self, zdim=256, d=256, layers=4, heads=8, drop=0.15):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(zdim), nn.Linear(zdim, d))
        self.turn = nn.Embedding(256, d)
        self.col = nn.Embedding(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 2))
        self.head = nn.Sequential(nn.LayerNorm(4 * d), nn.Dropout(drop), nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 10))

    def forward(self, z, turn, col, mask):
        h = self.inp(z) + self.turn(turn) + self.col(col)[:, None]
        h = self.norm(self.enc(h, src_key_padding_mask=~mask))
        a = self.att(h).float().masked_fill(~mask[..., None], -1e4)
        w = torch.softmax(a, 1)  # [B, K, 2]
        hf = h.float()
        mu = torch.einsum("bkh,bkd->bhd", w, hf)
        mu2 = torch.einsum("bkh,bkd->bhd", w, hf * hf)
        sd = (mu2 - mu * mu).clamp(min=1e-5).sqrt()
        return self.head(torch.cat([mu.flatten(1), sd.flatten(1)], 1))


@torch.no_grad()
def predict_rows(model, data, rows, dev, bs=1024):
    model.eval()
    out = np.zeros((len(rows), 10), np.float32)
    order = np.argsort(rows)
    srt = rows[order]
    batches = [srt[i:i + bs] for i in range(0, len(srt), bs)]
    pos = 0
    for b in Loader(data, batches):
        _, z, tu, _, col, mask, _, _ = to_dev_t2(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = F.log_softmax(model(z, tu, col, mask).float(), dim=-1)
        out[order[pos:pos + len(z)]] = lp.cpu().numpy()
        pos += len(z)
    model.train()
    return out


def train_side(side, dump_dir, moves, hd_all, black, group, label, player, uval, tr_rows, te_rows, out_dir, dev, epochs=6):
    out_p = out_dir / f"seqrank_{side}.npz"
    if out_p.exists():
        print(f"{out_p} exists; skipping", flush=True)
        return dict(np.load(out_p))
    col_arr = (1 - black.astype(np.int64)) if side == "own" else black.astype(np.int64)
    data = make_data(Path(dump_dir), moves, col_arr, hd=hd_all)
    g0 = np.flatnonzero(group == 0)
    # Map tr_rows to positions in g0
    tr_oof = np.zeros((len(tr_rows), 10), np.float32)
    val_lp = np.zeros((len(uval), 10), np.float32)
    te_lp = np.zeros((len(te_rows), 10), np.float32)
    ADJ = np.exp(-1)

    for fold in (0, 1):
        tr_idx = g0[(player[g0] % 2) != fold]
        va_idx = g0[(player[g0] % 2) == fold]
        model = SeqRankNet(zdim=256, d=256, layers=4, heads=8, drop=0.15).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
        bs = 512
        spe = len(tr_idx) // bs
        total = spe * epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=total, pct_start=0.05)
        gen = torch.Generator(device=dev).manual_seed(100 + fold)
        best_nll, best_sd = 9e9, None
        for ep in range(epochs):
            t0 = time.time()
            perm = np.random.default_rng(fold * 100 + ep).permutation(tr_idx)
            batches = [perm[i * bs:(i + 1) * bs] for i in range(spe)]
            tl = 0.0
            for b in Loader(data, batches):
                rb, z, tu, _, col, mask, _, _ = to_dev_t2(b, dev, keep_min=24, gen=gen)
                y = torch.from_numpy(label[rb].astype(np.int64)).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(z, tu, col, mask), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tl += loss.item()
            vlp = predict_rows(model, data, uval, dev)
            vnll = float(-vlp[np.arange(len(uval)), label[uval]].mean())
            d_err = np.abs(vlp.argmax(1) - label[uval])
            vsc = float(np.where(d_err == 0, 1.0, np.where(d_err == 1, ADJ, 0.0)).mean())
            print(f"[{side} f{fold} ep{ep+1}] {time.time()-t0:.1f}s loss={tl/spe:.4f} val_game_nll={vnll:.4f} val_game_sc={vsc:.4f}", flush=True)
            if vnll < best_nll:
                best_nll = vnll
                best_sd = {k: v.cpu() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        # OOF predictions for tr_rows belonging to this fold
        m_tr = (player[tr_rows] % 2) == fold
        tr_oof[m_tr] = predict_rows(model, data, tr_rows[m_tr], dev)
        val_lp += 0.5 * predict_rows(model, data, uval, dev)
        te_lp += 0.5 * predict_rows(model, data, te_rows, dev)

    # Question-level validation score of SeqRank alone
    vnll = float(-val_lp[np.arange(len(uval)), label[uval]].mean())
    print(f"[{side} DONE] 2-fold avg val_game_nll={vnll:.4f}", flush=True)
    res = {"tr_E": tr_oof.astype(np.float16), "val_E": val_lp.astype(np.float16), "te_E": te_lp.astype(np.float16)}
    np.savez(out_dir / f"tmp_{side}.npz", **res)
    os.replace(out_dir / f"tmp_{side}.npz", out_p)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="task2_seq.npz")
    ap.add_argument("--players", default="task2_player.npy")
    ap.add_argument("--set", default="setkfl/set_pfkfla.npz")
    ap.add_argument("--dump_own", default="runs/t2dump_own")
    ap.add_argument("--dump_opp", default="runs/t2dump_opp")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--out", default="runs/seqrank")
    a = ap.parse_args()

    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(a.data)
    moves, group, label = d["moves"], d["group"], d["label"].astype(np.int64)
    black = d["black"].astype(bool)
    hd_all = d["hd"] if "hd" in d.files else None
    uval = np.unique(d["val_rows"])
    player = np.load(a.players)
    zs = np.load(a.set)
    tr_rows, te_rows = zs["tr_rows"], zs["te_rows"]

    r_own = train_side("own", a.dump_own, moves, hd_all, black, group, label, player, uval, tr_rows, te_rows, out, dev, a.epochs)
    r_opp = train_side("opp", a.dump_opp, moves, hd_all, black, group, label, player, uval, tr_rows, te_rows, out, dev, a.epochs)

    # Save combined 20-d feature file in oppfeat format
    comb = {
        "tr_E": np.hstack([r_own["tr_E"], r_opp["tr_E"]]).astype(np.float16),
        "val_E_f0": np.hstack([r_own["val_E"], r_opp["val_E"]]).astype(np.float16),
        "val_E_f1": np.hstack([r_own["val_E"], r_opp["val_E"]]).astype(np.float16),
        "te_E_f0": np.hstack([r_own["te_E"], r_opp["te_E"]]).astype(np.float16),
        "te_E_f1": np.hstack([r_own["te_E"], r_opp["te_E"]]).astype(np.float16),
    }
    np.savez("setkfl/seqrank20.npz", **comb)
    print("wrote setkfl/seqrank20.npz", comb["tr_E"].shape, flush=True)


if __name__ == "__main__":
    main()
