"""Rank-conditioned move predictor for Task 2 (runs on the GPU box; numpy + numba + torch).

    python rankpolicy.py train --data task2_seq.npz --exclude kg_train_rows.npy --out runs/p1
    python rankpolicy.py score --data task2_seq.npz --exclude kg_train_rows.npy --out runs/p1

A ResNet trunk reads the position from the side to move's view and a head gives one move
distribution per rank (10 x 362 logits). Training uses only the target player's moves (``--side
opp``: only the opponent's, still through the head of the target player's rank -- matchmaking pairs
similar ranks and the opponents differ game to game), each through the head of that player's rank, with a random board symmetry per batch. Training games
are group 0 minus ``--exclude`` (the KataGo-feature model's training games, so the scores
below are out-of-sample for it) and all validation/test players are unseen.

``train`` reports each epoch the policy accuracy and the competition metric on the validation
questions (rank log-likelihood summed over a fixed sample of each game's own moves).
``score`` replays every move of the excluded, validation-question and test games and writes
``<out>/moves.npz``: rows, offsets, and for each position the log prob of the played move under
each rank (float16 [P, 10]) plus its turn (whose move it is follows from turn and colour).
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
TEMPS = (1, 2, 4, 8, 16, 32, 64)
N_PLANES = 11


def planes(board, p1, p2, turn):
    """uint8 board [P, 361], prev moves, turn -> float planes [P, 11, 19, 19] (side to move's view)."""
    b = board.long()
    col = torch.where(b == 0, 0, torch.where(b < 4, 1, 2))
    lib = b % 4
    me = torch.where(turn % 2 == 0, 1, 2)[:, None]
    own, opp = col == me, (col != 0) & (col != me)
    ps = [own & (lib == 1), own & (lib == 2), own & (lib == 3),
          opp & (lib == 1), opp & (lib == 2), opp & (lib == 3), col == 0]
    idx = torch.arange(361, device=board.device)
    for m in (p1, p2):
        ps.append(m.long()[:, None] == idx)
    x = torch.stack(ps, 1).to(torch.bfloat16)
    one = torch.ones_like(x[:, :1])
    x = torch.cat([x, one, one * (turn.to(torch.bfloat16)[:, None, None] / 200)], 1)
    return x.view(-1, N_PLANES, 19, 19)


def sym_op(x, s):
    if s >= 4:
        x = x.flip(-1)
    return torch.rot90(x, s % 4, dims=(-2, -1))


def sym_maps(dev):
    """new_of_old[s, p] for the 8 symmetries (pass 361 and pad map to themselves)."""
    g = torch.arange(361).view(19, 19)
    out = torch.zeros(8, 363, dtype=torch.long)
    for s in range(8):
        out[s, sym_op(g, s).flatten()] = torch.arange(361)
        out[s, 361], out[s, 362] = 361, 362
    return out.to(dev)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.c2, self.b2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.b2(self.c2(h)))


class RankPolicy(nn.Module):
    def __init__(self, ch=128, blocks=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        self.trunk = nn.Sequential(*[Block(ch) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Conv2d(ch, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
                                  nn.Conv2d(ch, N_RANK, 1))
        self.pass_head = nn.Linear(ch, N_RANK)

    def forward(self, x):
        h = self.trunk(self.stem(x))
        board = self.head(h).flatten(2)  # [P, 10, 361]
        return torch.cat([board, self.pass_head(h.mean((2, 3)))[..., None]], 2)  # [P, 10, 362]


def q_score(glp, owner, truth, sizes, T):
    L = np.zeros((len(truth), N_RANK))
    np.add.at(L, owner, glp)
    L /= T
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    E = P.copy()
    E[:, 1:] += ADJ * P[:, :-1]
    E[:, :-1] += ADJ * P[:, 1:]
    d = np.abs(E.argmax(1) - truth)
    s = np.where(d == 0, 1.0, np.where(d == 1, ADJ, 0.0))
    return {"score": float(s.mean()), **{f"@{n}": float(s[sizes == n].mean()) for n in (5, 10, 15, 20)}}


def flat(arrs, valid=None):
    """[G, K, ...] position arrays -> [G*K, ...] (optionally keeping only valid positions)."""
    out = [a.reshape(-1, *a.shape[2:]) for a in arrs]
    return [o[valid] for o in out] if valid is not None else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "score", "embed"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--exclude", default="", help="rows (npy) kept out of training and scored")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--K", type=int, default=24, help="own-move positions per game per epoch")
    ap.add_argument("--eval_k", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=150000, help="games per CPU->GPU chunk")
    ap.add_argument("--bs", type=int, default=1024, help="positions per step")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--max_train", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0, help="steps per epoch cap (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side", default="own", choices=["own", "opp", "all"],
                    help="whose moves train the policy (and score it during training); labels stay the target's rank")
    ap.add_argument("--mmi", type=float, default=0.0,
                    help="weight of the discriminative (MMI) loss: CE over ranks of each game's summed move log-liks")
    ap.add_argument("--mmi_T", type=float, default=4.0, help="temperature on the summed log-liks in the MMI loss")
    ap.add_argument("--init", default="", help="checkpoint (best.pt) to fine-tune from")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"

    d = np.load(a.data)
    moves, black, group, label = d["moves"], d["black"], d["group"], d["label"]
    val_rows, val_owner, val_truth, val_sizes = d["val_rows"], d["val_owner"], d["val_truth"], d["val_sizes"]
    excl = np.load(a.exclude) if a.exclude else np.zeros(0, np.int64)
    train_rows = np.setdiff1d(np.flatnonzero(group == 0), excl)
    if a.max_train:
        train_rows = np.random.default_rng(0).choice(train_rows, a.max_train, replace=False)
    uval = np.unique(val_rows)
    test_rows = np.flatnonzero(group >= 2)
    lab = torch.from_numpy(label.astype(np.int64)).to(dev)
    maps = sym_maps(dev)
    model = RankPolicy(a.ch, a.blocks).to(dev).to(memory_format=torch.channels_last)
    if a.init and a.cmd == "train":
        model.load_state_dict(torch.load(a.init, map_location=dev)["model"])

    @torch.no_grad()
    def move_logp(arrs, bs=2048):
        """flat (board, move, p1, p2, turn) on the GPU -> log p(played move | rank) [P, 10]."""
        model.eval()
        board, mv, p1, p2, tn = arrs
        res = []
        for i in range(0, len(mv), bs):
            sl = slice(i, i + bs)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = planes(board[sl], p1[sl], p2[sl], tn[sl]).contiguous(memory_format=torch.channels_last)
                lg = F.log_softmax(model(x).float(), -1)
            m = mv[sl].long().clamp(max=361)
            res.append(lg.gather(2, m[:, None, None].expand(-1, N_RANK, 1))[..., 0])
        model.train()
        return torch.cat(res)

    def to_dev(arrs):
        return [torch.from_numpy(np.ascontiguousarray(x)).to(dev) for x in arrs]

    @torch.no_grad()
    def move_embed(arrs, seg, n_seg, bs=2048):
        """Per position [trunk global mean (ch), head hidden at the played point (ch)], summed per segment."""
        model.eval()
        board, mv, p1, p2, tn = arrs
        ch = model.head[0].out_channels
        S = torch.zeros(n_seg, 2 * ch, device=dev)
        for i in range(0, len(mv), bs):
            sl = slice(i, i + bs)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = planes(board[sl], p1[sl], p2[sl], tn[sl]).contiguous(memory_format=torch.channels_last)
                h = model.trunk(model.stem(x))
                z = model.head[:3](h)
            h, z = h.float(), z.float().flatten(2)
            m = mv[sl].long()
            zp = z.gather(2, m.clamp(max=360)[:, None, None].expand(-1, z.shape[1], 1))[..., 0]
            zp = zp * (m < 361).float()[:, None]
            S.index_add_(0, seg[sl], torch.cat([h.mean((2, 3)), zp], 1))
        model.train()
        return S

    if a.cmd == "embed":  # per game: 2 sides (own, opp) x 2 phases (turn < 60, >= 60) x 2*ch means
        model.load_state_dict(torch.load(out / "best.pt")["model"])
        rows = np.unique(np.concatenate([excl, uval, test_rows]))
        n_turns = (moves[rows] != BD.PAD).sum(1)
        res = np.zeros((len(rows), 4, 2 * a.ch), np.float16)
        t0 = time.time()
        for i in range(0, len(rows), 2000):
            r = rows[i:i + 2000]
            L = int(n_turns[i:i + 2000].max())
            keeps = np.tile(np.arange(L, dtype=np.int32), (len(r), 1))
            valid = (keeps < n_turns[i:i + 2000, None]).reshape(-1)
            arrs = to_dev(flat(BD.build_keeps(moves[r], keeps), valid))
            g = torch.from_numpy(np.repeat(np.arange(len(r)), n_turns[i:i + 2000])).to(dev)
            tn = arrs[4].long()
            b = torch.from_numpy(black[r].astype(bool)).to(dev)[g]
            own = (tn % 2 == 0) == b
            seg = g * 4 + (~own).long() * 2 + (tn >= 60).long()
            S = move_embed(arrs, seg, len(r) * 4)
            cnt = torch.bincount(seg, minlength=len(r) * 4).float()[:, None]
            res[i:i + len(r)] = (S / cnt.clamp(min=1)).view(len(r), 4, -1).cpu().numpy().astype(np.float16)
            if i % 20000 == 0:
                print(f"  embedded {i + len(r)}/{len(rows)} games {time.time() - t0:.0f}s", flush=True)
        np.savez(out / "embed.npz", rows=rows, emb=res.reshape(len(rows), -1))
        print(f"wrote {out / 'embed.npz'}: {res.shape} in {time.time() - t0:.0f}s", flush=True)
        return

    if a.cmd == "score":
        model.load_state_dict(torch.load(out / "best.pt")["model"])
        rows = np.unique(np.concatenate([excl, uval, test_rows]))
        n_turns = (moves[rows] != BD.PAD).sum(1)
        offsets = np.concatenate([[0], np.cumsum(n_turns)])
        lp_all, turn_all = np.zeros((offsets[-1], N_RANK), np.float16), np.zeros(offsets[-1], np.int16)
        t0 = time.time()
        for i in range(0, len(rows), 2000):
            r = rows[i:i + 2000]
            L = int(n_turns[i:i + 2000].max())
            keeps = np.tile(np.arange(L, dtype=np.int32), (len(r), 1))
            valid = (keeps < n_turns[i:i + 2000, None]).reshape(-1)
            arrs = to_dev(flat(BD.build_keeps(moves[r], keeps), valid))
            lp_all[offsets[i]:offsets[i + len(r)]] = move_logp(arrs).cpu().numpy()
            turn_all[offsets[i]:offsets[i + len(r)]] = arrs[4].cpu().numpy()
            if i % 20000 == 0:
                print(f"  scored {i + len(r)}/{len(rows)} games {time.time() - t0:.0f}s", flush=True)
        np.savez(out / "moves.npz", rows=rows, offsets=offsets, logp=lp_all, turn=turn_all,
                 black=black[rows], label=label[rows], group=group[rows])
        print(f"wrote {out / 'moves.npz'}: {offsets[-1]} positions in {time.time() - t0:.0f}s", flush=True)
        return

    print(f"train games {len(train_rows)}; val question games {len(uval)}", flush=True)
    t0 = time.time()
    ev = BD.build(moves[uval], black[uval], a.eval_k, 12345, a.side)
    ev = to_dev(flat(ev))
    ev_rank = torch.from_numpy(np.repeat(label[uval], a.eval_k).astype(np.int64)).to(dev)
    print(f"eval positions built in {time.time() - t0:.0f}s", flush=True)

    chunks_per_ep = math.ceil(len(train_rows) / a.chunk)
    spe = (len(train_rows) * a.K) // a.bs
    if a.max_steps:
        spe = min(spe, a.max_steps)
    total = spe * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    warm = max(1, min(2000, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, {spe} steps/epoch, "
          f"{chunks_per_ep} chunks/epoch", flush=True)

    # chunk j of epoch ep: built on the CPU while the previous one trains
    jobs = [(ep, j) for ep in range(a.epochs) for j in range(chunks_per_ep)]
    perms = {ep: np.random.default_rng(a.seed * 100 + ep).permutation(train_rows) for ep in range(a.epochs)}
    ready = {}

    def prep(k):
        ep, j = jobs[k]
        r = perms[ep][j * a.chunk:(j + 1) * a.chunk]
        arrs = flat(BD.build(moves[r], black[r], a.K, 1000 + a.seed * 100 + ep * 50 + j, a.side))
        ready[k] = arrs + [np.repeat(r, a.K)]

    prep(0)
    best, log, step = -1.0, [], 0
    steps_per_chunk = spe // chunks_per_ep
    t_ep = time.time()
    tl = ta = nl = 0.0
    for k, (ep, j) in enumerate(jobs):
        board, mv, p1, p2, tn, rr = to_dev(ready.pop(k))
        th = threading.Thread(target=prep, args=(k + 1,)) if k + 1 < len(jobs) else None
        if th:
            th.start()
        perm = torch.randperm(len(mv), device=dev)
        gb = a.bs // a.K  # MMI: whole games per batch (positions of a game are contiguous, K each)
        gperm = torch.randperm(len(mv) // a.K, device=dev)
        kar = torch.arange(a.K, device=dev)
        for i in range(steps_per_chunk):
            if a.mmi:
                gp = gperm[i * gb:(i + 1) * gb]
                if len(gp) < gb:
                    break
                p = (gp[:, None] * a.K + kar).flatten()
            else:
                p = perm[i * a.bs:(i + 1) * a.bs]
                if len(p) < a.bs:
                    break
            s = int(torch.randint(8, ()))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = sym_op(planes(board[p], p1[p], p2[p], tn[p]), s).contiguous(memory_format=torch.channels_last)
                lg = model(x)
            y = lab[rr[p]]
            logits = lg[torch.arange(len(p), device=dev), y].float()  # head of the player's rank
            tgt = maps[s][mv[p].long()]
            loss = F.cross_entropy(logits, tgt)
            if a.mmi:
                lp = F.log_softmax(lg.float(), -1).gather(2, tgt[:, None, None].expand(-1, N_RANK, 1))[..., 0]
                gl = lp.view(gb, a.K, N_RANK).sum(1) / a.mmi_T
                loss = loss + a.mmi * F.cross_entropy(gl, y.view(gb, a.K)[:, 0])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if i % 100 == 0:
                tl, ta, nl = tl + loss.item(), ta + (logits.argmax(1) == tgt).float().mean().item(), nl + 1
            if i % 2000 == 0:
                print(f"  ep {ep + 1} chunk {j + 1}/{chunks_per_ep} step {i}/{steps_per_chunk} "
                      f"loss {tl / nl:.3f} acc {ta / nl:.3f} {time.time() - t_ep:.0f}s", flush=True)
        del board, mv, p1, p2, tn, rr
        if th:
            th.join()
        if j + 1 < chunks_per_ep:
            continue
        # end of epoch: policy quality and rank discrimination on the validation questions
        t_train = time.time() - t_ep
        lp = move_logp(ev)  # [P, 10]
        own = lp.gather(1, ev_rank[:, None])[:, 0]
        glp = lp.view(len(uval), a.eval_k, N_RANK).sum(1).cpu().numpy()
        vpos = {r: i for i, r in enumerate(uval)}
        g = glp[[vpos[r] for r in val_rows]]
        sc = {T: q_score(g, val_owner, val_truth, val_sizes, T) for T in TEMPS}
        bestT = max(TEMPS, key=lambda T: sc[T]["score"])
        rec = {"epoch": ep + 1, "train_sec": round(t_train), "loss": round(tl / nl, 4), "train_acc": round(ta / nl, 3),
               "val_nll": round(float(-own.mean()), 4),
               "game_acc": round(float((glp.argmax(1) == label[uval]).mean()), 3),
               "score": round(sc[bestT]["score"], 4), "bestT": bestT}
        log.append({**rec, "T": sc})
        print(json.dumps(rec), flush=True)
        if rec["score"] > best:
            best = rec["score"]
            torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep + 1}, out / "best.pt")
        (out / "log.json").write_text(json.dumps(log, indent=1))
        t_ep, tl, ta, nl = time.time(), 0.0, 0.0, 0.0
    print(f"done; best score {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
