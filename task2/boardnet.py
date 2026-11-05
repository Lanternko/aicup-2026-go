"""Board-position rank model for Task 2 (runs on the GPU box; numpy + numba + torch).

    python boardnet.py --data task2_seq.npz --out runs/b1 [--epochs 4] [--blocks 6] [--ch 128]

Each training game contributes K positions of the target player's turns (``boards.build``),
redrawn with a new seed every epoch. A position is 12 planes relative to the target player
(own / opponent stones with 1, 2, 3+ liberties, empty, the move played, the two previous moves,
a constant, turn / 200). A ResNet trunk encodes each position as [global mean, global max,
features at the move point]; the K position vectors of a game are averaged, combined with the
HD / colour embedding, and a 10-way head is trained with game-level cross-entropy.
Every epoch scores the validation questions (fixed positions, ``--eval_k`` per game) with the
competition metric; the best epoch's per-game log-probs for validation and test rows go to
``<out>/logp.npz`` (same layout as ``rankseq``: val_logp aligned with ``val_rows``, test_rows,
test_logp).
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from . import boards as BD
except ImportError:
    import boards as BD

N_RANK = 10
ADJ = math.exp(-1)
TEMPS = (1, 2, 3, 4, 6, 8, 12, 16)
N_PLANES = 12


def planes(board, move, p1, p2, turn, black):
    """uint8 board [B, K, 361] etc. -> float planes [B*K, 12, 19, 19] (target player's view)."""
    Bn, K, _ = board.shape
    b = board.long()
    col = torch.where(b == 0, 0, torch.where(b < 4, 1, 2))  # 1 black, 2 white
    lib = b % 4
    own_c = torch.where(black.bool(), 1, 2)[:, None, None]
    own, opp = col == own_c, (col != 0) & (col != own_c)
    ps = [own & (lib == 1), own & (lib == 2), own & (lib == 3),
          opp & (lib == 1), opp & (lib == 2), opp & (lib == 3), col == 0]
    idx = torch.arange(361, device=board.device)
    for m in (move, p1, p2):
        ps.append(m.long()[..., None] == idx)  # pass / -1 give an empty plane
    x = torch.stack(ps, 2).to(torch.bfloat16)
    one = torch.ones_like(x[:, :, :1])
    x = torch.cat([x, one, one * (turn.to(torch.bfloat16)[..., None, None] / 200)], 2)
    return x.view(Bn * K, N_PLANES, 19, 19)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.c2, self.b2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.b2(self.c2(h)))


class BoardNet(nn.Module):
    def __init__(self, ch=128, blocks=6, d=256, drop=0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        self.trunk = nn.Sequential(*[Block(ch) for _ in range(blocks)])
        self.pos = nn.Sequential(nn.Linear(3 * ch, d), nn.ReLU(), nn.Linear(d, d))
        self.hd = nn.Embedding(4, d)
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(drop), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, N_RANK))

    def forward(self, x, move, hd, black):
        Bn, K = move.shape
        h = self.trunk(self.stem(x)).flatten(2)  # [B*K, ch, 361]
        mv = move.reshape(-1).long()
        at = torch.where((mv < 361)[:, None], h.gather(2, mv.clamp(max=360)[:, None, None].expand(-1, h.shape[1], 1))[..., 0], 0)
        v = torch.cat([h.mean(2), h.amax(2), at], 1)
        g = self.pos(v).view(Bn, K, -1).mean(1) + self.hd(hd.long() * 2 + black.long())
        return self.head(g)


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


def to_dev(arrs, dev):
    return [torch.from_numpy(a).to(dev) for a in arrs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--eval_k", type=int, default=32)
    ap.add_argument("--bs", type=int, default=128, help="games per step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--max_train", type=int, default=0, help="use only this many training games (smoke test)")
    ap.add_argument("--max_steps", type=int, default=0, help="stop each epoch after this many steps (smoke test)")
    ap.add_argument("--use_val", action="store_true", help="also train on validation players (final model)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"

    d = np.load(a.data)
    moves, black, hd, group, label = d["moves"], d["black"], d["hd"], d["group"], d["label"]
    val_rows, val_owner, val_truth, val_sizes = d["val_rows"], d["val_owner"], d["val_truth"], d["val_sizes"]
    train_rows = np.flatnonzero(group <= (1 if a.use_val else 0))
    if a.max_train:
        train_rows = np.random.default_rng(0).choice(train_rows, a.max_train, replace=False)
    test_rows = np.flatnonzero(group >= 2)
    uval = np.unique(val_rows)
    print(f"train games {len(train_rows)}; val question games {len(uval)}; test {len(test_rows)}", flush=True)

    def make(rows, K, seed):
        return BD.build(moves[rows], black[rows], K, seed)

    t0 = time.time()
    ev_val = to_dev(make(uval, a.eval_k, 12345), dev)
    ev_test = to_dev(make(test_rows, a.eval_k, 12345), dev)
    print(f"eval positions built in {time.time() - t0:.0f}s", flush=True)
    meta = {k: torch.from_numpy(v.astype(np.int64)).to(dev) for k, v in (("hd", hd), ("black", black), ("y", label))}

    model = BoardNet(a.ch, a.blocks).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    spe = len(train_rows) // a.bs
    if a.max_steps:
        spe = min(spe, a.max_steps)
    total = spe * a.epochs
    warm = max(1, min(1000, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, {spe} steps/epoch", flush=True)

    @torch.no_grad()
    def logp(ev, rows, bs=256):
        model.eval()
        res = []
        for i in range(0, len(rows), bs):
            sl = slice(i, i + bs)
            r = torch.from_numpy(rows[sl]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = planes(*(e[sl] for e in ev), meta["black"][r]).contiguous(memory_format=torch.channels_last)
                res.append(F.log_softmax(model(x, ev[1][sl], meta["hd"][r], meta["black"][r]).float(), -1).cpu())
        model.train()
        return torch.cat(res).numpy()

    # positions for the next epoch are built on the CPU while the current one trains
    nxt = {}

    def prep(ep):
        nxt[ep] = make(train_rows, a.K, 1000 + a.seed * 100 + ep)

    prep(0)
    best, log = -1.0, []
    vpos = {r: i for i, r in enumerate(uval)}
    vidx = np.array([vpos[r] for r in val_rows])
    for ep in range(a.epochs):
        tr = to_dev(nxt.pop(ep), dev)
        th = threading.Thread(target=prep, args=(ep + 1,)) if ep + 1 < a.epochs else None
        if th:
            th.start()
        rows_t = torch.from_numpy(train_rows).to(dev)
        perm = torch.randperm(len(train_rows), device=dev)
        t0, tl, ta, nl = time.time(), 0.0, 0.0, 0
        for i in range(spe):
            p = perm[i * a.bs:(i + 1) * a.bs]
            r = rows_t[p]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = planes(*(e[p] for e in tr), meta["black"][r]).contiguous(memory_format=torch.channels_last)
                logits = model(x, tr[1][p], meta["hd"][r], meta["black"][r])
            loss = F.cross_entropy(logits.float(), meta["y"][r], label_smoothing=a.smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if i % 100 == 0:
                tl, ta, nl = tl + loss.item(), ta + (logits.argmax(1) == meta["y"][r]).float().mean().item(), nl + 1
            if i % 1000 == 0:
                print(f"  ep {ep + 1} step {i}/{spe} loss {tl / nl:.3f} acc {ta / nl:.3f} {time.time() - t0:.0f}s", flush=True)
        t_train = time.time() - t0
        del tr
        if th:
            th.join()
        lp_u = logp(ev_val, uval)
        lp = lp_u[vidx]
        rec = {"epoch": ep + 1, "train_sec": round(t_train), "sec": round(time.time() - t0),
               "loss": round(tl / nl, 4), "train_acc": round(ta / nl, 3),
               "game_acc": round(float((lp.argmax(1) == val_truth[val_owner]).mean()), 3)}
        sc = {T: q_score(lp, val_owner, val_truth, val_sizes, T) for T in TEMPS}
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
    np.savez_compressed(out / "logp.npz", val_logp=logp(ev_val, uval)[vidx], test_rows=test_rows,
                        test_logp=logp(ev_test, test_rows), epoch=ck["epoch"])
    print(f"best epoch {ck['epoch']}; wrote {out / 'logp.npz'}", flush=True)


if __name__ == "__main__":
    main()
