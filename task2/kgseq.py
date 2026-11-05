"""Sequence rank model over per-move KataGo features (``data/kg/`` from ``task2.kgfeat``).

    python -m task2.kgseq pack                                  # local: write data/kg/kgseq.npz
    python kgseq.py train --data kgseq.npz --out runs/k1        # GPU box (numpy + torch)

The HGB model (``task2.kgmodel``) only sees per-game averages; this one reads every turn: main-net
log prob / top-1 / winrate / scoreLead, the score and winrate lost by the move, and the human-SL
log prob at each rank profile (target player's turns), plus side, turn position and HD/colour.
Small Transformer, masked mean pooling, 10-way head. Each epoch scores the analysed validation
questions with the competition metric; the best epoch's per-game log-probs for validation and
test rows go to ``<out>/logp.npz`` (same layout as ``rankseq``: val_logp, test_rows, test_logp).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np

T_MAX, N_RANK = 180, 10
ADJ = math.exp(-1)
TEMPS = (1, 2, 3, 4, 6, 8, 12, 16)


# ---------------------------------------------------------------- packing (local, numpy only)

def per_turn(feat: np.ndarray, n_turns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[n, T, 10] raw KataGo columns -> [n, T, C] float16 channels (NaN -> 0) and valid mask."""
    n, T, _ = feat.shape
    f = feat.astype(np.float32)
    valid = np.arange(T)[None] < n_turns[:, None]
    lp, top1, wr, lead, H = f[..., 0], f[..., 1], f[..., 2], f[..., 3], f[..., 4:]
    loss = np.full((n, T), np.nan, np.float32)
    loss[:, :-1] = lead[:, :-1] + lead[:, 1:]  # score lost by the move (side-to-move view)
    wloss = np.full((n, T), np.nan, np.float32)
    wloss[:, :-1] = wr[:, :-1] - (1 - wr[:, 1:])
    nxt = np.zeros_like(valid)
    nxt[:, :-1] = valid[:, 1:]
    loss[~nxt], wloss[~nxt] = np.nan, np.nan
    has_h = ~np.isnan(H).any(-1)
    with np.errstate(all="ignore"):
        Hrel = H - np.nanmean(H, -1, keepdims=True)
    ch = [np.clip(lp, -14, 0) / 5, top1, wr - 0.5, np.clip(lead, -60, 60) / 20,
          np.clip(loss, -5, 30) / 5, np.clip(wloss, -0.5, 1),
          (loss > 2).astype(np.float32), (loss > 10).astype(np.float32)]
    ch += [np.clip(H[..., k], -14, 0) / 5 for k in range(H.shape[-1])]
    ch += [np.clip(Hrel[..., k], -5, 5) for k in range(H.shape[-1])]
    X = np.stack(ch, -1)
    X = np.concatenate([X, (~np.isnan(loss))[..., None], has_h[..., None]], -1)
    X = np.where(np.isnan(X) | ~valid[..., None], 0, X)
    return X.astype(np.float16), valid


def pack(out: Path = Path("data/kg/kgseq.npz"), kg2: bool = False):
    import pandas as pd

    from . import kgmodel
    from .kgmodel import SEQ, load_parts
    kgmodel.USE_KG2 = kg2
    seq = np.load(SEQ)
    parts = {k: load_parts(k) for k in ("train", "val", "test")}
    rows = np.concatenate([parts[k][0] for k in parts])
    split = np.concatenate([np.full(len(parts[k][0]), i, np.int8) for i, k in enumerate(parts)])
    X = np.concatenate([per_turn(parts[k][1], parts[k][2])[0] for k in parts])
    n_turns = np.concatenate([parts[k][2] for k in parts])
    # validation questions whose games were all analysed (same rule as kgmodel.run_eval)
    va_rows = parts["val"][0]
    done = pd.Series(np.isin(seq["val_rows"], va_rows)).groupby(seq["val_owner"]).all()
    vq = done.index[done.to_numpy()].to_numpy()
    keep = np.isin(seq["val_owner"], vq)
    remap = {q: i for i, q in enumerate(vq)}
    pos = {r: i for i, r in enumerate(rows)}
    np.savez_compressed(out, X=X, n_turns=n_turns, rows=rows, split=split,
             black=seq["black"][rows], hd=seq["hd"][rows], label=seq["label"][rows],
             vq_idx=np.array([pos[r] for r in seq["val_rows"][keep]]),
             vq_owner=np.array([remap[o] for o in seq["val_owner"][keep]]),
             vq_truth=seq["val_truth"][vq], vq_sizes=seq["val_sizes"][vq], vq=vq)
    print(f"wrote {out}: X {X.shape}, splits {np.bincount(split)}, {len(vq)} val questions")


# ---------------------------------------------------------------- training (GPU box)

def expected_decide(P):
    E = P.copy()
    E[:, 1:] += ADJ * P[:, :-1]
    E[:, :-1] += ADJ * P[:, 1:]
    return E.argmax(1)


def q_score(logp, owner, truth, sizes, T):
    L = np.zeros((len(truth), N_RANK))
    np.add.at(L, owner, logp)
    L /= T
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    d = np.abs(expected_decide(P) - truth)
    s = np.where(d == 0, 1.0, np.where(d == 1, ADJ, 0.0))
    return {"score": float(s.mean()), "exact": float((d == 0).mean()),
            **{f"@{n}": float(s[sizes == n].mean()) for n in (5, 10, 15, 20)}}


def train(a):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class KgNet(nn.Module):
        def __init__(self, d, layers, drop):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(C_IN, d), nn.GELU(), nn.Linear(d, d))
            self.pos = nn.Embedding(T_MAX, d)
            self.side = nn.Embedding(2, d)
            self.hd = nn.Embedding(4, d)
            layer = nn.TransformerEncoderLayer(d, d // 32, d * 4, drop, batch_first=True, norm_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, N_RANK))

        def forward(self, x, n, hd, black):
            L = x.shape[1]
            t = torch.arange(L, device=x.device)[None]
            pad = t >= n[:, None]
            own = ((t % 2 == 0) == black.bool()[:, None]).long()
            h = self.inp(x) + self.pos.weight[:L] + self.side(own) + self.hd(hd * 2 + black)[:, None]
            h = self.norm(self.enc(h, src_key_padding_mask=pad))
            keep = (~pad).unsqueeze(-1).float()
            return self.head((h * keep).sum(1) / keep.sum(1).clamp(min=1))

    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(a.data))
    C_IN = d["X"].shape[-1]
    dev = "cuda"
    X = torch.from_numpy(d["X"]).to(dev)
    n_t = torch.from_numpy(d["n_turns"].astype(np.int64)).clamp(min=1).to(dev)
    hd = torch.from_numpy(d["hd"].astype(np.int64)).to(dev)
    black = torch.from_numpy(d["black"].astype(np.int64)).to(dev)
    y = torch.from_numpy(d["label"].astype(np.int64)).to(dev)
    split = d["split"]
    tr = torch.from_numpy(np.flatnonzero(split <= (1 if a.use_val else 0))).to(dev)
    vq_idx, vq_owner, vq_truth, vq_sizes = d["vq_idx"], d["vq_owner"], d["vq_truth"], d["vq_sizes"]
    test_idx = np.flatnonzero(split == 2)
    print(f"train {len(tr)} games, {len(d['vq'])} val questions, {len(test_idx)} test games", flush=True)

    model = KgNet(a.d, a.layers, a.drop).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    spe = len(tr) // a.bs
    total = spe * a.epochs
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, {total} steps", flush=True)

    @torch.no_grad()
    def logp(idx, bs=2048):
        model.eval()
        res = []
        for i in range(0, len(idx), bs):
            r = torch.from_numpy(idx[i:i + bs]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                res.append(F.log_softmax(model(X[r].float(), n_t[r], hd[r], black[r]).float(), -1).cpu())
        model.train()
        return torch.cat(res).numpy()

    best, log = -1.0, []
    for ep in range(a.epochs):
        t0 = time.time()
        perm = tr[torch.randperm(len(tr), device=dev)]
        tl = ta = 0.0
        for i in range(spe):
            r = perm[i * a.bs:(i + 1) * a.bs]
            n = n_t[r]
            if a.crop:  # random truncation: the model sees short and long games
                n = torch.minimum(n, torch.randint(40, T_MAX + 1, n.shape, device=dev))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(X[r].float(), n, hd[r], black[r])
            loss = F.cross_entropy(logits.float(), y[r], label_smoothing=a.smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += loss.item() / spe
            ta += (logits.argmax(1) == y[r]).float().mean().item() / spe
        lp = logp(vq_idx)
        rec = {"epoch": ep + 1, "loss": round(tl, 4), "train_acc": round(ta, 3), "sec": round(time.time() - t0),
               "game_acc": round(float((lp.argmax(1) == vq_truth[vq_owner]).mean()), 3)}
        sc = {T: q_score(lp, vq_owner, vq_truth, vq_sizes, T) for T in TEMPS}
        bestT = max(TEMPS, key=lambda T: sc[T]["score"])
        rec.update(score=round(sc[bestT]["score"], 4), bestT=bestT)
        log.append({**rec, "T": sc})
        print(json.dumps(rec), flush=True)
        key = ep if a.use_val else rec["score"]
        if key > best:
            best = key
            torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep + 1}, out / "best.pt")
    (out / "log.json").write_text(json.dumps(log, indent=1))
    ck = torch.load(out / "best.pt")
    model.load_state_dict(ck["model"])
    np.savez_compressed(out / "logp.npz", val_logp=logp(vq_idx), val_rows=d["rows"][vq_idx],
                        test_rows=d["rows"][test_idx], test_logp=logp(test_idx), epoch=ck["epoch"])
    print(f"best epoch {ck['epoch']}; wrote {out / 'logp.npz'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "train"])
    ap.add_argument("--data", default="kgseq.npz")
    ap.add_argument("--out", default="runs/k1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--crop", action="store_true")
    ap.add_argument("--use_val", action="store_true", help="also train on the analysed validation games")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kg2", action="store_true", help="pack: add the extra human-SL profiles")
    a = ap.parse_args()
    pack(Path("data/kg/kgseq2.npz") if a.kg2 else Path("data/kg/kgseq.npz"), a.kg2) if a.cmd == "pack" else train(a)
