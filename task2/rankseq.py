"""Sequence rank classifier for Task 2 (runs on the GPU box; needs numpy + torch).

    python rankseq.py --data task2_seq.npz --out runs/r1 [--epochs 8] [--seq 256] [--use_val]

Transformer over the whole move sequence (both players' moves; a per-token side embedding says
whether the move is the target player's), masked mean pooling, 10-way rank head trained with
cross-entropy. Every epoch the validation questions packed by ``task2.seqdata`` are scored with
the competition metric (per-question sum of per-game log-probs / T, expected-score decision).
The best epoch's per-game log-probs for validation and test rows go to ``<out>/logp.npz``.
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

N_TOK, PAD, N_RANK = 363, 362, 10
ADJ = math.exp(-1)
TEMPS = (1, 2, 3, 4, 6, 8, 12, 16)


class RankNet(nn.Module):
    def __init__(self, seq_len=256, d=256, layers=6, heads=8, ff=1024, drop=0.1):
        super().__init__()
        self.tok = nn.Embedding(N_TOK, d, padding_idx=PAD)
        self.pos = nn.Embedding(seq_len, d)
        self.side = nn.Embedding(2, d)  # 1 = target player's move
        self.hd = nn.Embedding(4, d)  # hd * 2 + black
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, N_RANK))

    def forward(self, x, hd, black):
        pad = x == PAD
        L = x.shape[1]
        even = (torch.arange(L, device=x.device) % 2 == 0)[None]
        own = (even == black.bool()[:, None]).long()
        h = self.tok(x) + self.pos.weight[:L] + self.side(own) + self.hd(hd * 2 + black)[:, None]
        h = self.norm(self.enc(h, src_key_padding_mask=pad))
        keep = (~pad).unsqueeze(-1).float()
        h = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.head(h)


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


@torch.no_grad()
def logp_rows(model, moves, hd, black, rows, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        r = torch.from_numpy(rows[i:i + bs]).to(moves.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(F.log_softmax(model(moves[r].long(), hd[r].long(), black[r].long()).float(), -1).cpu())
    model.train()
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--use_val", action="store_true", help="also train on validation players (final model)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = dict(np.load(a.data))
    dev = "cuda"
    moves = torch.from_numpy(d["moves"][:, : a.seq].astype(np.int16)).to(dev)
    hd = torch.from_numpy(d["hd"]).to(dev)
    black = torch.from_numpy(d["black"]).to(dev)
    group = d["group"]
    y_all = torch.from_numpy(d["label"].astype(np.int64)).to(dev)
    train_rows = np.flatnonzero(group <= (1 if a.use_val else 0))
    val_rows, val_owner, val_truth, val_sizes = d["val_rows"], d["val_owner"], d["val_truth"], d["val_sizes"]
    test_rows = np.flatnonzero(group >= 2)
    print(f"train games {len(train_rows)}; val question games {len(val_rows)}; test rows {len(test_rows)}", flush=True)

    model = RankNet(a.seq, a.d, a.layers, a.d // 32, a.d * 4).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps_per_epoch = len(train_rows) // a.bs
    total = steps_per_epoch * a.epochs
    warm = min(1000, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, {total} steps", flush=True)

    best, log = -1.0, []
    tr = torch.from_numpy(train_rows).to(dev)
    for ep in range(a.epochs):
        t0 = time.time()
        perm = tr[torch.randperm(len(tr), device=dev)]
        tl = ta = 0.0
        for i in range(steps_per_epoch):
            r = perm[i * a.bs:(i + 1) * a.bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(moves[r].long(), hd[r].long(), black[r].long())
            loss = F.cross_entropy(logits.float(), y_all[r], label_smoothing=a.smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if i % 50 == 0:
                tl += loss.item()
                ta += (logits.argmax(1) == y_all[r]).float().mean().item()
        n_log = (steps_per_epoch + 49) // 50
        rec = {"epoch": ep + 1, "loss": tl / n_log, "train_acc": ta / n_log, "sec": round(time.time() - t0)}
        lp = logp_rows(model, moves, hd, black, val_rows)
        rec["game_acc"] = float((lp.argmax(1) == val_truth[val_owner]).mean())
        rec["T"] = {T: q_score(lp, val_owner, val_truth, val_sizes, T) for T in TEMPS}
        bestT = max(TEMPS, key=lambda T: rec["T"][T]["score"])
        rec["score"], rec["bestT"] = rec["T"][bestT]["score"], bestT
        log.append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k != "T"}) + " " +
              json.dumps(rec["T"][bestT]), flush=True)
        key = ep if a.use_val else rec["score"]
        if key > best:
            best = key
            torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep + 1}, out / "best.pt")
    (out / "log.json").write_text(json.dumps(log, indent=1))

    ck = torch.load(out / "best.pt")
    model.load_state_dict(ck["model"])
    np.savez_compressed(out / "logp.npz", val_logp=logp_rows(model, moves, hd, black, val_rows),
                        test_rows=test_rows, test_logp=logp_rows(model, moves, hd, black, test_rows),
                        epoch=ck["epoch"])
    print(f"best epoch {ck['epoch']}; wrote {out / 'logp.npz'}", flush=True)


if __name__ == "__main__":
    main()
