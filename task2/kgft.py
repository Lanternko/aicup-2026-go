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
import os
import signal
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
    def __init__(self, m, cond=False, n_extra=0):
        super().__init__()
        self.cond = cond
        if cond:  # kfc: (side, rank) embedding added to the trunk input, zero-init = the unconditioned net
            self.rank_emb = nn.Embedding(N_HEAD, m.conv_spatial.out_channels)
            nn.init.zeros_(self.rank_emb.weight)
        self.conv_spatial, self.linear_global = m.conv_spatial, m.linear_global
        self.metadata_encoder, self.blocks = m.metadata_encoder, m.blocks
        self.norm_trunkfinal, self.act_trunkfinal = m.norm_trunkfinal, m.act_trunkfinal
        # n_extra: heads for external (Fox) ranks after the 20 competition heads (--fox_heads, E-123)
        self.heads = nn.ModuleList([copy.deepcopy(m.policy_head) for _ in range(N_HEAD + n_extra)])

    def forward(self, sp, gl, meta, cond=None):
        mask = sp[:, 0:1]
        msh = mask.sum((2, 3), keepdim=True)
        ms = mask.sum()
        out = self.conv_spatial(sp) + self.linear_global(gl)[..., None, None] \
            + self.metadata_encoder(meta, None)[..., None, None]
        if cond is not None:
            out = out + self.rank_emb(cond).to(out.dtype)[..., None, None]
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
    ap.add_argument("--skip_loss", type=float, default=6.0, help="train: skip steps whose batch loss is above this")
    ap.add_argument("--max_skip", type=int, default=0,
                    help="train: more skipped steps than this since the last resume save = diverged: do not save, "
                         "halve the lr (out/lr_scale.json) and exit 3; rerunning continues from the last healthy "
                         "resume.pt with the lower lr (0 = off)")
    ap.add_argument("--max_train", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--evals_per_epoch", type=int, default=1)
    ap.add_argument("--score_k", type=int, default=0, help="moves scored per game (0: all)")
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--debug_steps", type=int, default=0,
                    help="train: print every step's loss / grad norm for this many steps, then exit without saving")
    ap.add_argument("--debug_frozen", action="store_true", help="with --debug_steps: no optimizer steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="", help="train: start from this best.pt's model weights")
    ap.add_argument("--mmi", type=float, default=0.0,
                    help="weight of the game-level rank cross-entropy (MMI) added to the move loss")
    ap.add_argument("--mmi_k", type=int, default=16, help="MMI: positions per game in a batch (bs/mmi_k games)")
    ap.add_argument("--mmi_T", type=float, default=2.0, help="MMI: temperature on the summed log-liks")
    ap.add_argument("--score_max", type=int, default=0, help="score: only the first n games (smoke test)")
    ap.add_argument("--score_subset", default="", help="score: keep only these excluded (training) rows (npy)")
    ap.add_argument("--score_eval_only", action="store_true", help="score: validation and test games only")
    ap.add_argument("--score_strat", type=int, default=0,
                    help="score: per game up to this many moves per (side, phase 0-40/40-100/100+) cell")
    ap.add_argument("--score_tag", default="", help="score: write moves_{own,opp}<tag>.npz")
    ap.add_argument("--cond", action="store_true",
                    help="kfc: condition the trunk on (side, rank) through a learned embedding; scoring then "
                         "runs one forward per rank (10x)")
    ap.add_argument("--fox_heads", type=int, default=0,
                    help="train: rows with label >= 10 (foxdata.py, Fox rank = label - 10) train these extra "
                         "heads, both sides; score/evaluate use only the 20 competition heads (E-123)")
    ap.add_argument("--fox_per_epoch", type=int, default=0,
                    help="train: each epoch uses all competition rows plus a different disjoint slice of this many "
                         "Fox rows (rank-stratified), so more Fox games cost no extra steps (E-137)")
    a = ap.parse_args()
    assert not (a.fox_heads and (a.cond or a.mmi)), "--fox_heads with --cond/--mmi not implemented"
    assert not (a.cond and a.mmi), "--cond with --mmi not implemented"
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    # gq PAUSE=checkpoint: the same command line can be rerun after a pause; finished stages are skipped
    if a.cmd == "train" and (out / "train_done.json").exists():
        print(f"{out}/train_done.json exists; training already finished (delete it to retrain)", flush=True)
        return
    if a.cmd == "score" and all((out / f"moves_{n}{a.score_tag}.npz").exists() for n in ("own", "opp")):
        print(f"{out}/moves_{{own,opp}}{a.score_tag}.npz exist; skipping (delete them to rescore)", flush=True)
        return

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
    if a.cmd == "score":  # the checkpoint knows how many extra (Fox) heads it has
        sd = torch.load(out / "best.pt", map_location=dev)["model"]
        hk = [k.removeprefix("_orig_mod.") for k in sd]
        a.fox_heads = len({k.split(".")[1] for k in hk if k.startswith("heads.")}) - N_HEAD
    n_lab = int(label[group == 0].max()) + 1
    assert n_lab <= N_RANK + a.fox_heads, f"labels up to {n_lab - 1} need --fox_heads"
    model = KGRank(load_kg(a.ckpt, a.kgpy, "cpu"), cond=a.cond, n_extra=a.fox_heads)
    model = model.to(dev).to(memory_format=torch.channels_last)
    if a.cmd == "score":
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd.items()})
    elif a.init:
        sd = torch.load(a.init, map_location=dev)["model"]
        miss, unexp = model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd.items()}, strict=False)
        assert not unexp and set(miss) <= {"rank_emb.weight"}, (miss, unexp)
        print(f"init from {a.init}; missing {miss}", flush=True)
    fwd = model if a.no_compile else torch.compile(model)

    def to_dev(arrs):
        return [torch.from_numpy(np.ascontiguousarray(x)).to(dev) for x in arrs]

    @torch.no_grad()
    def move_logp(arrs, opp=None):
        """flat (board, move, prev, ko, turn) on the GPU -> log p(played move | head) [P, 20].

        --cond: ``opp`` [P] bool (the position is the opponent's move) is required; the trunk runs once per
        rank r with condition and head r + 10*opp, and both halves of the output get those 10 values."""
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
            sp = sp.contiguous(memory_format=torch.channels_last)
            m = mv[sl].long().clamp(max=361)
            if not a.cond:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = fwd(sp, gl, me)[:n, :N_HEAD]
                lg = F.log_softmax(lg.float(), -1)
                res.append(lg.gather(2, m[:, None, None].expand(-1, N_HEAD, 1))[..., 0])
                continue
            side = opp[sl].long() * N_RANK
            if n < a.ebs:
                side = torch.cat([side, side[:1].expand(a.ebs - n)])
            cols = []
            for r in range(N_RANK):
                c = side + r
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = fwd(sp, gl, me, c)[:n]
                lg = lg[torch.arange(n, device=dev), c[:n]].float()
                cols.append(F.log_softmax(lg, -1).gather(1, m[:, None])[:, 0])
            lp = torch.stack(cols, 1)
            res.append(torch.cat([lp, lp], 1))
        return torch.cat(res)

    if a.cmd == "score":
        ex_s = np.intersect1d(excl, np.load(a.score_subset)) if a.score_subset else excl
        if a.score_eval_only:
            ex_s = ex_s[:0]
        rows = np.unique(np.concatenate([ex_s, uval, test_rows]))
        print(f"scoring {len(rows)} games ({len(ex_s)} excluded training games)", flush=True)
        if a.score_max:  # smoke test
            rows = rows[:a.score_max]
        n_turns = (moves[rows] != PAD).sum(1)
        rng = np.random.default_rng(777)
        strat = None
        if a.score_strat:  # stratified: up to score_strat moves in each (side, phase) cell
            strat = []
            for nt_g, b_g in zip(n_turns, black[rows]):
                t = np.arange(nt_g)
                own_t = (t % 2 == 0) == bool(b_g)
                kp = []
                for side in (own_t, ~own_t):
                    for lo, hi in ((0, 40), (40, 100), (100, 10 ** 6)):
                        c = t[side & (t >= lo) & (t < hi)]
                        kp.append(c if len(c) <= a.score_strat else rng.choice(c, a.score_strat, replace=False))
                strat.append(np.sort(np.concatenate(kp)))
            n_kept = np.array([len(x) for x in strat])
        else:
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
                if strat is not None:
                    kg = strat[i + g]
                    keeps[g, :len(kg)] = kg
                    keeps[g, len(kg):] = 32767  # never reached in the replay; dropped by `valid`
                    continue
                keeps[g] = np.arange(K) if nt[g] <= K else np.sort(rng.choice(nt[g], K, replace=False))
            valid = (keeps < nt[:, None]).reshape(-1)
            assert valid.sum() == n_kept[i:i + B].sum()
            arrs = to_dev(flat(kg_build_keeps(moves[r], keeps), valid))
            gi = torch.from_numpy(np.repeat(np.arange(len(r)), K)[valid]).to(dev)
            popp = (arrs[4] % 2 == 0) != blk[torch.from_numpy(r).to(dev)][gi]
            lp_all[offsets[i]:offsets[i + len(r)]] = move_logp(arrs, popp).cpu().numpy()
            turn_all[offsets[i]:offsets[i + len(r)]] = arrs[4].cpu().numpy()
            if i % 20000 == 0:
                print(f"  scored {i + len(r)}/{len(rows)} games {time.time() - t0:.0f}s", flush=True)
        for name, sl in (("own", slice(0, N_RANK)), ("opp", slice(N_RANK, N_HEAD))):
            np.savez(out / f"moves_{name}{a.score_tag}.npz", rows=rows, offsets=offsets, logp=lp_all[:, sl], turn=turn_all,
                     black=black[rows], label=label[rows], group=group[rows])
        print(f"wrote {out}/moves_{{own,opp}}{a.score_tag}.npz: {offsets[-1]} positions in {time.time() - t0:.0f}s", flush=True)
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
            sopp = torch.full((len(evs[side][1]),), side == "opp", device=dev)
            lp = move_logp(evs[side], sopp)[:, off:off + N_RANK]
            er = torch.from_numpy(np.repeat(label[e_u], a.eval_k).astype(np.int64)).to(dev)
            nll = float(-lp.gather(1, er[:, None]).mean())
            glp = lp.view(len(e_u), a.eval_k, N_RANK).sum(1).cpu().numpy()
            g = glp[[vpos[r] for r in e_rows]]
            sc = {T: q_score(g, e_owner, e_truth, e_sizes, T)["score"] for T in TEMPS}
            bT = max(TEMPS, key=sc.get)
            rec[side] = {"nll": round(nll, 4), "game_acc": round(float((glp.argmax(1) == label[e_u]).mean()), 3),
                         "score": round(sc[bT], 4), "bestT": bT}
        return rec

    ep_rows = {ep: train_rows for ep in range(a.epochs)}
    if a.fox_per_epoch:  # E-137: disjoint Fox slices per epoch, each stratified by Fox rank
        comp_r, fox_r = train_rows[label[train_rows] < 10], train_rows[label[train_rows] >= 10]
        frng = np.random.default_rng(777)
        slices = {ep: [] for ep in range(a.epochs)}
        for fk in np.unique(label[fox_r]):
            rr = frng.permutation(fox_r[label[fox_r] == fk])
            m = int(round(a.fox_per_epoch * len(rr) / len(fox_r)))
            assert m * a.epochs <= len(rr), f"Fox rank {fk}: {len(rr)} rows < {m} x {a.epochs} epochs"
            for ep in range(a.epochs):
                slices[ep].append(rr[ep * m:(ep + 1) * m])
        ep_rows = {ep: np.sort(np.concatenate([comp_r] + slices[ep])) for ep in range(a.epochs)}
        print(f"fox_per_epoch: {len(comp_r)} competition + "
              f"{[len(ep_rows[ep]) - len(comp_r) for ep in range(a.epochs)]} Fox rows per epoch "
              f"(of {len(fox_r)})", flush=True)
    n_ep = len(ep_rows[0])
    chunks_per_ep = math.ceil(n_ep / a.chunk)
    spe = (n_ep * a.K) // a.bs
    if a.max_steps:
        spe = min(spe, a.max_steps)
    total = spe * a.epochs
    head_p = list(model.heads.parameters()) + (list(model.rank_emb.parameters()) if a.cond else [])
    hid = {id(p) for p in head_p}
    trunk_p = [p for p in model.parameters() if id(p) not in hid]
    opt = torch.optim.AdamW([{"params": trunk_p, "lr": a.lr}, {"params": head_p, "lr": a.head_lr}],
                            weight_decay=a.wd)
    warm = max(1, min(1000, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, {spe} steps/epoch, "
          f"{chunks_per_ep} chunks/epoch", flush=True)
    # resume: out/resume.pt holds model, optimizer, schedule, RNG and the position inside the current chunk.
    # Written every 10 minutes, at chunk ends and on SIGTERM (gq pause); rerunning the same command continues.
    rpath, ppath = out / "resume.pt", out / "resume_prev.pt"  # prev = the save before the latest one
    if not rpath.exists() and ppath.exists():  # killed between the two renames in save_resume
        os.replace(ppath, rpath)
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    best, log, step, n_skip, k0, i0, perm0, gperm0 = -1.0, [], 0, 0, 0, 0, None, None
    if rpath.exists():
        R = torch.load(rpath, map_location="cpu", weights_only=False)
        model.load_state_dict(R["model"])
        opt.load_state_dict(R["opt"])
        sched.load_state_dict(R["sched"])
        torch.set_rng_state(R["rng_cpu"])
        torch.cuda.set_rng_state(R["rng_cuda"])
        best, log, step, n_skip, k0, i0 = R["best"], R["log"], R["step"], R["n_skip"], R["k"], R["i"]
        perm0, gperm0 = R["perm"], R["gperm"]
        lr_applied = R.get("lr_scale", 1.0)
        print(f"resumed from {rpath}: job {k0} step-in-chunk {i0}, global step {step}, best {best:.4f}", flush=True)
    else:
        lr_applied = 1.0
        rec0 = evaluate()
        print(json.dumps({"step": 0, **rec0}), flush=True)
    # divergence guard (--max_skip): lr_scale.json holds the lr multiplier after rollbacks; the scheduler's base
    # lrs are rescaled from the multiplier already baked into resume.pt (or 1 on a fresh start).
    spath = out / "lr_scale.json"
    lr_scale = json.loads(spath.read_text())["scale"] if spath.exists() else 1.0
    if lr_scale != lr_applied:
        sched.base_lrs = [b * lr_scale / lr_applied for b in sched.base_lrs]
        print(f"lr scale {lr_scale} (was {lr_applied}): base lrs {sched.base_lrs}", flush=True)
    skip_saved = n_skip

    def rollback(why):
        # the latest save can already be on its way out (loss creeps up before the blow-up), so go one save back
        spath.write_text(json.dumps({"scale": lr_scale * 0.5}))
        back = ppath.exists()
        if back:
            os.replace(ppath, rpath)
        print(f"DIVERGED ({why}): {n_skip - skip_saved} skipped steps since the last save at global step {step}; "
              f"{'rolled back to resume_prev.pt' if back else 'resume.pt kept'}, lr scale {lr_scale} -> "
              f"{lr_scale * 0.5}; exit 3", flush=True)
        os._exit(3)

    def save_resume(k, i, perm, gperm):
        R = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
             "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(), "best": best, "log": log,
             "step": step, "n_skip": n_skip, "k": k, "i": i, "perm": perm, "gperm": gperm, "lr_scale": lr_scale}
        torch.save(R, out / "resume.pt.tmp")
        if rpath.exists():
            os.replace(rpath, ppath)
        os.replace(out / "resume.pt.tmp", rpath)

    jobs = [(ep, j) for ep in range(a.epochs) for j in range(chunks_per_ep)]
    perms = {ep: np.random.default_rng(a.seed * 100 + ep).permutation(ep_rows[ep]) for ep in range(a.epochs)}
    ready = {}

    def prep(k):
        ep, j = jobs[k]
        r = perms[ep][j * a.chunk:(j + 1) * a.chunk]
        arrs = flat(kg_build(moves[r], black[r], a.K, 1000 + a.seed * 100 + ep * 50 + j, "all"))
        ready[k] = arrs + [np.repeat(r, a.K)]

    prep(k0)
    eval_at = set(int(round(c)) for c in np.linspace(0, chunks_per_ep, a.evals_per_epoch + 1)[1:])
    steps_per_chunk = spe // chunks_per_ep
    t_ep = time.time()
    t_save = time.time()
    tl = ta = nl = 0.0
    for k, (ep, j) in enumerate(jobs):
        if k < k0:
            continue
        board, mv, prev, ko, tn, rr = to_dev(ready.pop(k))
        th = threading.Thread(target=prep, args=(k + 1,)) if k + 1 < len(jobs) else None
        if th:
            th.start()
        perm = torch.randperm(len(mv), device=dev)
        gperm = None
        if a.mmi:  # whole games: positions of a game are contiguous, a.K each; mmi_k of them per batch
            gb = a.bs // a.mmi_k
            gperm = torch.randperm(len(mv) // a.K, device=dev)
        i_start = 0
        if k == k0 and perm0 is not None:  # resumed inside this chunk: same order, skip the steps already done
            perm, gperm, i_start = perm0.to(dev), (gperm0.to(dev) if gperm0 is not None else None), i0
        for i in range(i_start, steps_per_chunk):
            if a.max_skip and n_skip - skip_saved > a.max_skip:
                rollback("skips")
            if stop["flag"] or time.time() - t_save > 600:
                save_resume(k, i, perm, gperm)
                t_save, skip_saved = time.time(), n_skip
                if stop["flag"]:
                    print(f"SIGTERM: saved {rpath} at job {k} step-in-chunk {i}; exiting", flush=True)
                    os._exit(0)  # do not wait for the prep thread (gq GRACE is 120 s)
            if a.mmi:
                gp = gperm[i * gb:(i + 1) * gb]
                if len(gp) < gb:
                    break
                sub = torch.rand(gb, a.K, device=dev).argsort(1)[:, :a.mmi_k]
                p = (gp[:, None] * a.K + sub).flatten()
            else:
                p = perm[i * a.bs:(i + 1) * a.bs]
                if len(p) < a.bs:
                    break
            s = int(torch.randint(8, ()))
            sp, gl, me = kg_inputs(board[p], prev[p], ko[p], tn[p], mrows)
            sp = sym_op(sp, s).contiguous(memory_format=torch.channels_last)
            g = rr[p]
            opp = (tn[p] % 2 == 0) != blk[g]
            hsel = lab[g] + N_RANK * opp.long()
            if a.fox_heads:  # Fox rows (label 10 + Fox rank): one head per Fox rank, both sides
                hsel = torch.where(lab[g] >= N_RANK, N_HEAD + lab[g] - N_RANK, hsel)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = fwd(sp, gl, me, hsel if a.cond else None)
            logits = lg[torch.arange(len(p), device=dev), hsel].float()
            tgt = maps[s][mv[p].long()]
            loss = F.cross_entropy(logits, tgt)
            opt.zero_grad(set_to_none=True)
            sched.step()
            if a.debug_steps:
                print(f"dbg i {i} loss {loss.item():.4f} lr {sched.get_last_lr()}", flush=True)
                a.debug_steps -= 1
                if not a.debug_steps:
                    os._exit(0)
                if a.debug_frozen:
                    continue
            if not torch.isfinite(loss) or loss.item() > a.skip_loss:  # guard against blow-ups (seen at lr 1e-4)
                n_skip += 1
                continue
            if a.mmi:  # log p(move | each rank) through the head group of the move's side, summed per game
                off = (N_RANK * opp.long())[:, None] + torch.arange(N_RANK, device=dev)
                lgr = lg.float().gather(1, off[..., None].expand(-1, -1, lg.shape[-1]))
                lpr = F.log_softmax(lgr, -1).gather(2, tgt[:, None, None].expand(-1, N_RANK, 1))[..., 0]
                gll = lpr.view(gb, a.mmi_k, N_RANK).sum(1) / a.mmi_T
                mloss = F.cross_entropy(gll, lab[g].view(gb, a.mmi_k)[:, 0])
                if torch.isfinite(mloss):
                    loss = loss + a.mmi * mloss
                    if i % 2000 == 0:
                        print(f"    mmi {mloss.item():.3f}", flush=True)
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
    (out / "train_done.json").write_text(json.dumps({"best": best, "step": step}))
    rpath.unlink(missing_ok=True)
    ppath.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
