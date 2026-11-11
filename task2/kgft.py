"""Fine-tune KataGo's human-SL net (b18c384nbt-humanv0) as a rank-conditioned move model (GPU box).

    python kgft.py train --data task2_seq.npz --exclude fold1_rows.npy --out runs/kf0 \
        --ckpt ../kgft/b18c384nbt-humanv0.ckpt --kgpy ../kgft/kg/python
    python kgft.py score ... --out runs/kf0 --score_k 64

The pretrained trunk reads the position in KataGo's own input format (22 spatial planes, 19 global
features, metadata row with both ranks unknown) and 20 copies of its policy head give one move
distribution per (side, rank): heads 0-9 for the target player's moves under each rank, 10-19 for
the opponent's moves under the target player's rank (cf. rankpolicy --side own / --side opp). All
moves of the training games are used, each through the head of its side and the target's rank.

``train`` reports, like rankpolicy, the rank score on the validation questions from 24 sampled own
moves per game (the same positions as rankpolicy's eval: pf0 0.476) and from 24 opponent moves
(po0 0.551). ``score`` writes ``<out>/moves_own.npz`` (heads 0-9) and ``<out>/moves_opp.npz``
(heads 10-19) for the excluded, validation and test games, in rankpolicy's moves.npz format, over
all moves or ``--score_k`` sampled moves per game.

Input approximations: no ladder features (planes 14-17 zero), simple ko only, no passes in the data.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import functools
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from . import boards as BD
    from .boards import N, PAD, PASS, _group, _neigh, njit, prange
    from .rankpolicy import N_RANK, TEMPS, flat, q_score, sym_maps, sym_op
except ImportError:
    import boards as BD
    from boards import N, PAD, PASS, _group, _neigh, njit, prange
    from rankpolicy import N_RANK, TEMPS, flat, q_score, sym_maps, sym_op

N_HEAD = 2 * N_RANK


# ---------------------------------------------------------------- replay (numba)
@njit(cache=True)
def _encode4(board, out, stack, seen, members, nb, libmark, stamp):
    """0 empty; black 1..4 / white 9..12 = group liberties 1, 2, 3, 4+."""
    for p in range(N * N):
        out[p] = 0
    for p in range(N * N):
        if board[p] != 0 and out[p] == 0:
            stamp += 1
            n_m, n_l = _group(board, p, stack, seen, members, nb, libmark, stamp)
            v = (0 if board[p] == 1 else 8) + min(n_l, 4)
            for i in range(n_m):
                out[members[i]] = v
    return stamp


@njit(cache=True)
def _kg_one(moves, n, keep, board_out, move_out, prev_out, ko_out, turn_out):
    board = np.zeros(N * N, np.int8)
    stack = np.empty(N * N, np.int32)
    members = np.empty(N * N, np.int32)
    seen = np.zeros(N * N, np.int64)
    libmark = np.zeros(N * N, np.int64)
    nb = np.empty(4, np.int32)
    nb2 = np.empty(4, np.int32)
    stamp = 0
    ko = -1
    j = 0
    for t in range(n):
        while j < len(keep) and keep[j] == t:
            stamp = _encode4(board, board_out[j], stack, seen, members, nb, libmark, stamp)
            move_out[j] = moves[t]
            for i in range(5):
                prev_out[j, i] = moves[t - 1 - i] if t - 1 - i >= 0 else -1
            ko_out[j] = ko
            turn_out[j] = t
            j += 1
        m = moves[t]
        ko = -1
        if m >= PASS:
            continue
        me = 1 if t % 2 == 0 else 2
        opp = 3 - me
        if board[m] != 0:
            continue
        board[m] = me
        k = _neigh(m, nb2)
        n_cap, cap_at = 0, -1
        for i in range(k):
            r = nb2[i]
            if board[r] == opp:
                stamp += 1
                n_m, n_l = _group(board, r, stack, seen, members, nb, libmark, stamp)
                if n_l == 0:
                    n_cap += n_m
                    cap_at = members[0]
                    for q in range(n_m):
                        board[members[q]] = 0
        if n_cap == 1:
            stamp += 1
            n_m, n_l = _group(board, m, stack, seen, members, nb, libmark, stamp)
            if n_m == 1 and n_l == 1:
                ko = cap_at
    return j


@njit(parallel=True, cache=True, nogil=True)
def _kg_all(moves, n_turns, keeps, board_out, move_out, prev_out, ko_out, turn_out):
    for g in prange(moves.shape[0]):
        _kg_one(moves[g], n_turns[g], keeps[g], board_out[g], move_out[g], prev_out[g], ko_out[g], turn_out[g])


def kg_build_keeps(moves, keeps):
    """Positions at the given sorted turns per game -> (board, move, prev[5], ko, turn), [G, K, ...]."""
    n_turns = (moves != PAD).sum(1).astype(np.int32)
    keeps = np.ascontiguousarray(keeps, np.int32)
    G, K = keeps.shape
    board = np.zeros((G, K, N * N), np.uint8)
    mv, ko, tn = (np.zeros((G, K), np.int16) for _ in range(3))
    prev = np.full((G, K, 5), -1, np.int16)
    _kg_all(moves.astype(np.int16), n_turns, keeps, board, mv, prev, ko, tn)
    return [board, mv, prev, ko, tn]


def kg_build(moves, black, K, seed=0, side="all"):
    n_turns = (moves != PAD).sum(1).astype(np.int32)
    return kg_build_keeps(moves, BD.choose_turns(n_turns, black, K, seed, side))


# ---------------------------------------------------------------- inputs (GPU)
def kg_inputs(board, prev, ko, turn, meta_rows):
    """-> spatial [P, 22, 19, 19], global [P, 19], meta [P, 192] for the side to move (bf16/fp32)."""
    P = board.shape[0]
    b = board.long()
    col = torch.where(b == 0, 0, torch.where(b < 8, 1, 2))
    lib = b & 7
    me = torch.where(turn % 2 == 0, 1, 2)
    stone = col > 0
    idx = torch.arange(361, device=board.device)
    z = torch.zeros_like(stone)
    ps = [torch.ones_like(stone), col == me[:, None], stone & (col != me[:, None]),
          stone & (lib == 1), stone & (lib == 2), stone & (lib == 3), ko.long()[:, None] == idx, z, z]
    for i in range(5):
        ps.append(prev[:, i].long()[:, None] == idx)
    ps += [z] * 8
    sp = torch.stack(ps, 1).to(torch.bfloat16).view(P, 22, 19, 19)
    gl = torch.zeros(P, 19, device=board.device)
    gl[:, 5] = torch.where(me == 1, -6.5, 7.5) / 20.0
    gl[:, 9] = 1.0
    gl[:, 10] = 1.0
    return sp, gl, meta_rows[me - 1]


def meta_rows(kgpy, dev):
    sys.path.insert(0, kgpy)
    from sgfmetadata import SGFMetadata
    md = SGFMetadata(bIsHuman=True, wIsHuman=True, bRankIsUnknown=True, wRankIsUnknown=True,
                     gameDate=datetime.date(2020, 1, 1), source=SGFMetadata.SOURCE_FOX)
    rows = [md.get_metadata_row(p, 361) for p in ("b", "w")]
    return torch.tensor(np.stack(rows), dtype=torch.float32, device=dev)


def load_kg(ckpt, kgpy, dev):
    sys.path.insert(0, kgpy)
    _load = torch.load
    torch.load = functools.partial(_load, weights_only=False)  # official KataGo release checkpoint
    try:
        from load_model import load_model
        model, swa, _ = load_model(ckpt, use_swa=True, device="cpu", pos_len=19, verbose=False)
    finally:
        torch.load = _load
    m = swa.module if swa is not None and hasattr(swa, "module") else (swa or model)
    return m


class KGRank(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.conv_spatial, self.linear_global = m.conv_spatial, m.linear_global
        self.metadata_encoder, self.blocks = m.metadata_encoder, m.blocks
        self.norm_trunkfinal, self.act_trunkfinal = m.norm_trunkfinal, m.act_trunkfinal
        self.heads = nn.ModuleList([copy.deepcopy(m.policy_head) for _ in range(N_HEAD)])

    def forward(self, sp, gl, meta):
        mask = sp[:, 0:1]
        msh = mask.sum((2, 3), keepdim=True)
        ms = mask.sum()
        out = self.conv_spatial(sp) + self.linear_global(gl)[..., None, None] \
            + self.metadata_encoder(meta, None)[..., None, None]
        for blk in self.blocks:
            out = blk(out, mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)
        out = self.act_trunkfinal(self.norm_trunkfinal(out, mask=mask, mask_sum=ms))
        return torch.stack([h(out, mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)[:, 0]
                            for h in self.heads], 1)  # [P, 20, 362]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "score"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="../kgft/b18c384nbt-humanv0.ckpt")
    ap.add_argument("--kgpy", default="../kgft/kg/python")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--K", type=int, default=16, help="positions (both sides) per game per epoch")
    ap.add_argument("--eval_k", type=int, default=24)
    ap.add_argument("--eval_games", type=int, default=0, help="subsample validation questions' games (0 all)")
    ap.add_argument("--chunk", type=int, default=100000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--ebs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-5, help="trunk (1e-4 diverged mid-epoch)")
    ap.add_argument("--head_lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max_train", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--evals_per_epoch", type=int, default=1)
    ap.add_argument("--score_k", type=int, default=0, help="moves scored per game (0: all)")
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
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
    blk = torch.from_numpy(black.astype(bool)).to(dev)
    maps = sym_maps(dev)
    mrows = meta_rows(a.kgpy, dev)
    model = KGRank(load_kg(a.ckpt, a.kgpy, "cpu")).to(dev).to(memory_format=torch.channels_last)
    if a.cmd == "score":
        model.load_state_dict(torch.load(out / "best.pt", map_location=dev)["model"])
    fwd = model if a.no_compile else torch.compile(model)

    def to_dev(arrs):
        return [torch.from_numpy(np.ascontiguousarray(x)).to(dev) for x in arrs]

    @torch.no_grad()
    def move_logp(arrs):
        """flat (board, move, prev, ko, turn) on the GPU -> log p(played move | head) [P, 20]."""
        board, mv, prev, ko, tn = arrs
        res = []
        for i in range(0, len(mv), a.ebs):
            sl = slice(i, i + a.ebs)
            n = len(mv[sl])
            sp, gl, me = kg_inputs(board[sl], prev[sl], ko[sl], tn[sl], mrows)
            if n < a.ebs:  # pad to a fixed shape (compiled graph)
                pad = a.ebs - n
                sp = torch.cat([sp, sp[:1].expand(pad, -1, -1, -1)])
                gl, me = torch.cat([gl, gl[:1].expand(pad, -1)]), torch.cat([me, me[:1].expand(pad, -1)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = fwd(sp.contiguous(memory_format=torch.channels_last), gl, me)[:n]
            lg = F.log_softmax(lg.float(), -1)
            m = mv[sl].long().clamp(max=361)
            res.append(lg.gather(2, m[:, None, None].expand(-1, N_HEAD, 1))[..., 0])
        return torch.cat(res)

    if a.cmd == "score":
        rows = np.unique(np.concatenate([excl, uval, test_rows]))
        n_turns = (moves[rows] != PAD).sum(1)
        rng = np.random.default_rng(777)
        n_kept = np.minimum(n_turns, a.score_k) if a.score_k else n_turns
        offsets = np.concatenate([[0], np.cumsum(n_kept)])
        lp_all = np.zeros((offsets[-1], N_HEAD), np.float16)
        turn_all = np.zeros(offsets[-1], np.int16)
        t0 = time.time()
        B = 2000
        for i in range(0, len(rows), B):
            r = rows[i:i + B]
            nt = n_turns[i:i + B]
            K = int(n_kept[i:i + B].max())
            keeps = np.empty((len(r), K), np.int32)
            for g in range(len(r)):  # all turns (those >= nt[g] are dropped) or score_k sampled ones
                keeps[g] = np.arange(K) if nt[g] <= K else np.sort(rng.choice(nt[g], K, replace=False))
            valid = (keeps < nt[:, None]).reshape(-1)
            arrs = to_dev(flat(kg_build_keeps(moves[r], keeps), valid))
            lp_all[offsets[i]:offsets[i + len(r)]] = move_logp(arrs).cpu().numpy()
            turn_all[offsets[i]:offsets[i + len(r)]] = arrs[4].cpu().numpy()
            if i % 20000 == 0:
                print(f"  scored {i + len(r)}/{len(rows)} games {time.time() - t0:.0f}s", flush=True)
        for name, sl in (("own", slice(0, N_RANK)), ("opp", slice(N_RANK, N_HEAD))):
            np.savez(out / f"moves_{name}.npz", rows=rows, offsets=offsets, logp=lp_all[:, sl], turn=turn_all,
                     black=black[rows], label=label[rows], group=group[rows])
        print(f"wrote {out}/moves_{{own,opp}}.npz: {offsets[-1]} positions in {time.time() - t0:.0f}s", flush=True)
        return

    print(f"train games {len(train_rows)}; val question games {len(uval)}", flush=True)
    t0 = time.time()
    if a.eval_games:  # keep whole questions
        rng = np.random.default_rng(1)
        qs = rng.choice(len(val_truth), a.eval_games, replace=False)
        keepq = np.isin(val_owner, qs)
        e_rows, e_own = val_rows[keepq], val_owner[keepq]
        remap = -np.ones(len(val_truth), np.int64)
        remap[np.sort(qs)] = np.arange(len(qs))
        e_owner, e_truth, e_sizes = remap[e_own], val_truth[np.sort(qs)], val_sizes[np.sort(qs)]
    else:
        e_rows, e_owner, e_truth, e_sizes = val_rows, val_owner, val_truth, val_sizes
    e_u = np.unique(e_rows)
    evs = {}
    for side in ("own", "opp"):
        evs[side] = to_dev(flat(kg_build(moves[e_u], black[e_u], a.eval_k, 12345, side)))
    print(f"eval positions ({len(e_u)} games) built in {time.time() - t0:.0f}s", flush=True)

    def evaluate():
        rec = {}
        vpos = {r: i for i, r in enumerate(e_u)}
        for side, off in (("own", 0), ("opp", N_RANK)):
            lp = move_logp(evs[side])[:, off:off + N_RANK]
            er = torch.from_numpy(np.repeat(label[e_u], a.eval_k).astype(np.int64)).to(dev)
            nll = float(-lp.gather(1, er[:, None]).mean())
            glp = lp.view(len(e_u), a.eval_k, N_RANK).sum(1).cpu().numpy()
            g = glp[[vpos[r] for r in e_rows]]
            sc = {T: q_score(g, e_owner, e_truth, e_sizes, T)["score"] for T in TEMPS}
            bT = max(TEMPS, key=sc.get)
            rec[side] = {"nll": round(nll, 4), "game_acc": round(float((glp.argmax(1) == label[e_u]).mean()), 3),
                         "score": round(sc[bT], 4), "bestT": bT}
        return rec

    chunks_per_ep = math.ceil(len(train_rows) / a.chunk)
    spe = (len(train_rows) * a.K) // a.bs
    if a.max_steps:
        spe = min(spe, a.max_steps)
    total = spe * a.epochs
    head_p = list(model.heads.parameters())
    hid = {id(p) for p in head_p}
    trunk_p = [p for p in model.parameters() if id(p) not in hid]
    opt = torch.optim.AdamW([{"params": trunk_p, "lr": a.lr}, {"params": head_p, "lr": a.head_lr}],
                            weight_decay=a.wd)
    warm = max(1, min(1000, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, {spe} steps/epoch, "
          f"{chunks_per_ep} chunks/epoch", flush=True)
    rec0 = evaluate()
    print(json.dumps({"step": 0, **rec0}), flush=True)

    jobs = [(ep, j) for ep in range(a.epochs) for j in range(chunks_per_ep)]
    perms = {ep: np.random.default_rng(a.seed * 100 + ep).permutation(train_rows) for ep in range(a.epochs)}
    ready = {}

    def prep(k):
        ep, j = jobs[k]
        r = perms[ep][j * a.chunk:(j + 1) * a.chunk]
        arrs = flat(kg_build(moves[r], black[r], a.K, 1000 + a.seed * 100 + ep * 50 + j, "all"))
        ready[k] = arrs + [np.repeat(r, a.K)]

    prep(0)
    eval_at = set(int(round(c)) for c in np.linspace(0, chunks_per_ep, a.evals_per_epoch + 1)[1:])
    best, log, step = -1.0, [], 0
    steps_per_chunk = spe // chunks_per_ep
    t_ep = time.time()
    tl = ta = nl = 0.0
    n_skip = 0
    for k, (ep, j) in enumerate(jobs):
        board, mv, prev, ko, tn, rr = to_dev(ready.pop(k))
        th = threading.Thread(target=prep, args=(k + 1,)) if k + 1 < len(jobs) else None
        if th:
            th.start()
        perm = torch.randperm(len(mv), device=dev)
        for i in range(steps_per_chunk):
            p = perm[i * a.bs:(i + 1) * a.bs]
            if len(p) < a.bs:
                break
            s = int(torch.randint(8, ()))
            sp, gl, me = kg_inputs(board[p], prev[p], ko[p], tn[p], mrows)
            sp = sym_op(sp, s).contiguous(memory_format=torch.channels_last)
            g = rr[p]
            opp = (tn[p] % 2 == 0) != blk[g]
            hsel = lab[g] + N_RANK * opp.long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = fwd(sp, gl, me)
            logits = lg[torch.arange(len(p), device=dev), hsel].float()
            tgt = maps[s][mv[p].long()]
            loss = F.cross_entropy(logits, tgt)
            opt.zero_grad(set_to_none=True)
            sched.step()
            if not torch.isfinite(loss) or loss.item() > 6.0:  # guard against blow-ups (seen at lr 1e-4)
                n_skip += 1
                continue
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            if not torch.isfinite(gn):
                n_skip += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            step += 1
            if i % 100 == 0:
                tl, ta, nl = tl + loss.item(), ta + (logits.argmax(1) == tgt).float().mean().item(), nl + 1
            if i % 2000 == 0:
                print(f"  ep {ep + 1} chunk {j + 1}/{chunks_per_ep} step {i}/{steps_per_chunk} "
                      f"loss {tl / nl:.3f} acc {ta / nl:.3f} skip {n_skip} {time.time() - t_ep:.0f}s", flush=True)
        del board, mv, prev, ko, tn, rr
        if th:
            th.join()
        if (j + 1) not in eval_at:
            continue
        rec = {"epoch": ep + 1, "chunk": j + 1, "step": step, "sec": round(time.time() - t_ep),
               "loss": round(tl / max(nl, 1), 4), "train_acc": round(ta / max(nl, 1), 3), **evaluate()}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        sc = rec["own"]["score"] + rec["opp"]["score"]
        if sc > best:
            best = sc
            torch.save({"model": model.state_dict(), "args": vars(a), "step": step}, out / "best.pt")
        (out / "log.json").write_text(json.dumps(log, indent=1))
        tl = ta = nl = 0.0
    print(f"done; best own+opp score {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
