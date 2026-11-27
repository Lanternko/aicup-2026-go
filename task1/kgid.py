"""Task 1 player-ID embedding from the KataGo human-SL trunk (Fable consult 5, B1; GPU box, run from the Task 2 dir).

    python kgid.py train --seq ../aicup-go-task1/task1v2_seq.npz --exclude ../aicup-go-task1/excl_H1_rows.npy \
        --h1 H1_folds.npz --out runs/kgid0
    python kgid.py embed --seq ... --h1 H1_folds.npz --out runs/kgid0          # -> runs/kgid0/emb.npz
    python kgid.py dump --seq ... --h1 H1_folds.npz --out runs/kgid1           # -> dump_{z,turns,nv}.npy (seqagg)

The original humanv0 net (b18c384nbt) sees K of the row player's own positions per game (board before the move).
Per position: final trunk vector at the point actually played + board-mean trunk vector (384 + 384) -> MLP -> 256;
the game embedding is the mean over its positions, L2-normalised, trained with CosFace over the players of
half A (labels) + half B (new classes, minus --exclude rows). Group 1 (eval players) is never trained on, so the
verifier's simulated folds stay clean. The first --freeze blocks (and the stem) run without gradients.
No symmetry augmentation: board orientation is part of a player's style.

``train`` scores the 4 H1 folds (embedding only, centred question-mean cosine) every --eval_every steps and keeps
the best checkpoint. ``embed`` writes emb.npz (rows, emb float16) for H1 + group 1 + the test groups (>= 3).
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
    import kgft as KG
    import boards as BD
except ImportError:  # local checkout
    from task2 import kgft as KG
    from task2 import boards as BD

RANK_W = np.exp(-np.arange(5))
FOX_GROUP = 7  # task1.foxacct merge


class KGId(nn.Module):
    def __init__(self, m, freeze=12, out=256, hid=512, pol_feat=False):
        super().__init__()
        self.conv_spatial, self.linear_global, self.metadata_encoder = m.conv_spatial, m.linear_global, m.metadata_encoder
        self.blocks = m.blocks
        self.norm_trunkfinal, self.act_trunkfinal = m.norm_trunkfinal, m.act_trunkfinal
        self.freeze = freeze
        self.pol_feat = pol_feat
        c = m.conv_spatial.out_channels
        self.head = nn.Sequential(nn.LayerNorm(2 * c), nn.Linear(2 * c, hid), nn.GELU(), nn.Linear(hid, out))
        if pol_feat:
            self.policy_head = m.policy_head
            for p in self.policy_head.parameters():
                p.requires_grad_(False)
            self.pol_head = nn.Sequential(nn.LayerNorm(2 * c), nn.Linear(2 * c, hid), nn.GELU(), nn.Linear(hid, out))
            nn.init.zeros_(self.pol_head[-1].weight)
            nn.init.zeros_(self.pol_head[-1].bias)
        for mod in [self.conv_spatial, self.linear_global, self.metadata_encoder, *self.blocks[:freeze]]:
            for p in mod.parameters():
                p.requires_grad_(False)

    def trunk(self, sp, gl, meta):
        mask = sp[:, 0:1]
        msh = mask.sum((2, 3), keepdim=True)
        ms = mask.sum()
        with torch.no_grad():
            out = self.conv_spatial(sp) + self.linear_global(gl)[..., None, None] \
                + self.metadata_encoder(meta, None)[..., None, None]
            for blk in self.blocks[:self.freeze]:
                out = blk(out, mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)
        for blk in self.blocks[self.freeze:]:
            out = blk(out, mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)
        return self.act_trunkfinal(self.norm_trunkfinal(out, mask=mask, mask_sum=ms))  # [P, C, 19, 19]

    def forward(self, sp, gl, meta, mv, prev0=None):
        t4 = self.trunk(sp, gl, meta)
        h = t4.flatten(2)  # [P, C, 361]
        m = mv.long().clamp(max=360)
        at = h.gather(2, m[:, None, None].expand(-1, h.shape[1], 1))[..., 0]
        if not self.pol_feat:
            return self.head(torch.cat([at, h.mean(2)], 1).float())  # [P, out] (not normalised)
        # Policy-centered Fisher feature (at - E_{p0}[h]) + opponent's previous move feature
        mask = sp[:, 0:1]
        msh = mask.sum((2, 3), keepdim=True)
        ms = mask.sum()
        with torch.no_grad():
            pol = self.policy_head(t4.detach(), mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)[:, 0, :361].float()
            occ = (sp[:, 1] + sp[:, 2]).flatten(1) > 0.5
            occ = occ.scatter(1, m[:, None], False)
            p0 = F.softmax(pol.masked_fill(occ, -1e9), dim=-1)  # [P, 361]
        hf = h.float()
        atf = at.float()
        mu_h = torch.einsum("pcn,pn->pc", hf, p0)
        pol_diff = atf - mu_h
        if prev0 is not None:
            vp = (prev0 >= 0) & (prev0 < 361)
            pm = prev0.long().clamp(0, 360)
            at_prev = hf.gather(2, pm[:, None, None].expand(-1, hf.shape[1], 1))[..., 0] * vp[:, None].float()
        else:
            at_prev = torch.zeros_like(atf)
        base_out = self.head(torch.cat([atf, hf.mean(2)], 1))
        return base_out + self.pol_head(torch.cat([at_prev, pol_diff], 1))


class CosFace(nn.Module):
    def __init__(self, dim, n_classes, s=30.0, m=0.2):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, z, y):
        cos = z @ F.normalize(self.W, dim=-1).T
        logits = self.s * (cos - self.m * F.one_hot(y, cos.shape[1]))
        return F.cross_entropy(logits, y), (cos.argmax(1) == y).float().mean()


def h1_score(E: dict, h1: dict) -> dict:
    """E: row -> embedding. Embedding-only score on the 4 H1 folds (centred question-mean cosine)."""
    res = []
    for i in range(4):
        def means(rows, owner):
            X = np.stack([E[r] for r in rows])
            out = np.zeros((owner.max() + 1, X.shape[1]))
            np.add.at(out, owner, X)
            return out / np.bincount(owner)[:, None], X
        C, Xc = means(h1[f"fold{i}_cand"], h1[f"fold{i}_cand_owner"])
        Q, _ = means(h1[f"fold{i}_query"], h1[f"fold{i}_query_owner"])
        c = Xc.mean(0)
        C, Q = C - c, Q - c
        S = (Q / np.linalg.norm(Q, axis=1, keepdims=True)) @ (C / np.linalg.norm(C, axis=1, keepdims=True)).T
        top = np.argsort(-S, 1)[:, :5]
        s = ((top == h1[f"fold{i}_truth"][:, None]) * RANK_W).sum(1)
        sz = h1[f"fold{i}_sizes"]
        res.append({"score": float(s.mean()), **{f"@{n}": float(s[sz == n].mean()) for n in np.unique(sz)}})
    return {k: round(float(np.mean([r[k] for r in res])), 4) for k in res[0]} | {"folds": [round(r["score"], 4) for r in res]}


def w_from_dump(dump_dir: Path, rows, y, n_cls):
    """CosFace W init: class means of the dumped games' (valid-position mean, L2-normalised) embeddings."""
    Z = np.load(dump_dir / "dump_z.npy", mmap_mode="r")
    NV = np.load(dump_dir / "dump_nv.npy")
    W = np.zeros((n_cls, Z.shape[2]))
    for i in range(0, len(rows), 4096):
        r = np.sort(rows[i:i + 4096])
        yy = y[i:i + 4096][np.argsort(rows[i:i + 4096])]
        nv = NV[r].astype(np.float32)
        m = (np.arange(Z.shape[1])[None] < nv[:, None]).astype(np.float32)
        e = (Z[r].astype(np.float32) * m[..., None]).sum(1) / np.maximum(nv, 1)[:, None]
        np.add.at(W, yy, e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8))
    return (W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


DUMP_CHUNK = 2000  # games per dump chunk (~1 min on a 5090): the resume / checkpoint unit


def dump_turns(moves, black, rows, K, seed):
    """[len(rows), K] own turns per game: K sorted random own turns, or (short game) all of them padded with the
    last one; nv = number of valid (distinct) positions, the rest is padding to mask out."""
    n_turns = (moves[rows] != KG.PAD).sum(1)
    rng = np.random.default_rng(seed)
    T = np.empty((len(rows), K), np.int32)
    nv = np.empty(len(rows), np.int16)
    for i, g in enumerate(rows):
        own = np.arange(0 if black[g] else 1, n_turns[i], 2)
        if len(own) >= K:
            T[i], nv[i] = np.sort(rng.choice(own, K, replace=False)), K
        else:
            nv[i] = len(own)
            if not len(own):  # no own move: any legal turn index, fully masked
                own = np.array([max(int(n_turns[i]) - 1, 0)])
            T[i] = np.concatenate([own, np.full(K - len(own), own[-1])])
    return T, nv


def dump(a, out, model, positions, moves, black, h1, h1_rows):
    """seqagg input (Fable consult 6, 3.3): for every seq row, --embed_k own positions' head outputs (float16
    [N, K, 256], not normalised) + their turn indices + valid count, as .npy memmaps in --out.

    Resumable (gq spec 6.5): chunks of DUMP_CHUNK games, `dump_done.npy` marks finished chunks; SIGTERM finishes
    the current chunk and exits; rerunning the same command continues. Chunks holding H1 rows go first, and once
    they are done the H1 emb-only score of the dump (mean of valid positions) is printed as a sanity check
    (should match `embed` at the same K within the +-0.005 sampling noise, L-008)."""
    import os
    import signal

    sd = torch.load(out / "best.pt", map_location="cuda")
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd["model"].items()})
    model.eval()
    K, N = a.embed_k, len(moves)
    n_ch = math.ceil(N / DUMP_CHUNK)

    def mm(name, shape, dt):
        p = out / name
        return np.lib.format.open_memmap(p, mode="r+" if p.exists() else "w+", dtype=dt, shape=shape)

    Z, TU, NV = mm("dump_z.npy", (N, K, 256), np.float16), mm("dump_turns.npy", (N, K), np.int16), \
        mm("dump_nv.npy", (N,), np.int16)
    done_p = out / "dump_done.npy"
    done = np.load(done_p) if done_p.exists() else np.zeros(n_ch, bool)
    assert len(done) == n_ch and Z.shape == (N, K, 256), "dump files from another K / seq: delete them first"
    h1_ch = np.unique(h1_rows // DUMP_CHUNK)
    order = np.concatenate([h1_ch, np.setdiff1d(np.arange(n_ch), h1_ch)])
    todo = [c for c in order if not done[c]]
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    print(f"dump K {K}: {N} rows, {n_ch} chunks, {len(todo)} to do (H1 chunks {len(h1_ch)} first); "
          f"model step {sd['step']}", flush=True)

    def build(c):
        r = np.arange(c * DUMP_CHUNK, min(N, (c + 1) * DUMP_CHUNK))
        T, nv = dump_turns(moves, black, r, K, a.embed_seed + int(c))
        return r, T, nv, KG.kg_build_keeps(moves[r], T)

    def h1_check():
        nv = NV[h1_rows].astype(np.float32)
        m = (np.arange(K)[None] < nv[:, None]).astype(np.float32)
        z = (Z[h1_rows].astype(np.float32) * m[..., None]).sum(1) / np.maximum(nv, 1)[:, None]
        z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
        print(f"H1 emb-only from dump (K {K}, valid positions only): {h1_score(dict(zip(h1_rows, z)), h1)}",
              flush=True)

    t0, n_run = time.time(), 0
    nxt = [None]
    th = None
    if todo:
        nxt[0] = build(todo[0])
    for k, c in enumerate(todo):
        r, T, nv, built = nxt[0]
        if k + 1 < len(todo):
            th = threading.Thread(target=lambda c2=todo[k + 1]: nxt.__setitem__(0, build(c2)))
            th.start()
        Z[r] = positions(built).view(len(r), K, -1).half().cpu().numpy()
        TU[r], NV[r] = T, nv
        Z.flush(), TU.flush(), NV.flush()
        done[c] = True
        np.save(out / "dump_done.tmp.npy", done)
        os.replace(out / "dump_done.tmp.npy", done_p)
        n_run += 1
        if n_run == 1 or n_run % 20 == 0 or k + 1 == len(todo):
            el = time.time() - t0
            print(f"  {done.sum()}/{n_ch} chunks; {n_run * DUMP_CHUNK * K / el:.0f} pos/s; "
                  f"ETA {(len(todo) - k - 1) * el / n_run / 3600:.1f} h", flush=True)
        if done[h1_ch].all() and not getattr(h1_check, "ran", False):
            h1_check()
            h1_check.ran = True
        if th:
            th.join()
            th = None
        if stop[0] or (a.max_steps and n_run >= a.max_steps):
            print(f"stopped after {n_run} chunks (SIGTERM or --max_steps); rerun the same command to continue",
                  flush=True)
            return
    if done.all():
        if not todo:
            h1_check()
        (out / "dump_meta.json").write_text(json.dumps({"K": K, "seed": a.embed_seed, "step": sd["step"],
                                                        "rows": N, "chunk": DUMP_CHUNK}))
        print("dump complete", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "embed", "dump"])
    ap.add_argument("--seq", required=True)
    ap.add_argument("--h1", required=True, help="H1_folds.npz (4 dev folds, seq rows)")
    ap.add_argument("--exclude", default="", help="seq rows never trained on (H1 players); empty = final model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="../kgft/b18c384nbt-humanv0.ckpt")
    ap.add_argument("--kgpy", default="../kgft/kg/python")
    ap.add_argument("--freeze", type=int, default=12)
    ap.add_argument("--K", type=int, default=16, help="own positions per training game")
    ap.add_argument("--eval_k", type=int, default=24, help="own positions per game when scoring H1 during training")
    ap.add_argument("--embed_k", type=int, default=96, help="E-119: K96 > K48 by +0.014 on H1 (K48 draws vary +-0.005)")
    ap.add_argument("--games", type=int, default=32, help="games per step")
    ap.add_argument("--chunk", type=int, default=20000, help="games per CPU board-building chunk")
    ap.add_argument("--ebs", type=int, default=768, help="positions per forward when embedding")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5, help="unfrozen trunk blocks")
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--eval_every", type=int, default=5000, help="steps")
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test")
    ap.add_argument("--max_train", type=int, default=0, help="smoke test: subsample training games")
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--h1_only", action="store_true", help="embed: only the H1 dev rows")
    ap.add_argument("--keeps", choices=["rand", "first", "late"], default="rand",
                    help="embed: which own positions -- rand = K random own turns (as trained); first = the first K "
                         "own turns; late = K random own turns from own move --late_from on")
    ap.add_argument("--late_from", type=int, default=48, help="embed --keeps late: 0-based own-move index to start at")
    ap.add_argument("--embed_seed", type=int, default=12345, help="embed: position-sampling seed")
    ap.add_argument("--emb_name", default="emb.npz")
    ap.add_argument("--save_last", action="store_true", help="checkpoint at every eval regardless of the H1 score")
    ap.add_argument("--use_eval", action="store_true", help="final: also train on group 1 (eval players)")
    ap.add_argument("--use_cand", action="store_true", help="final: also train on test candidates (groups 3, 5)")
    ap.add_argument("--init", default="", help="train: start from this kgid best.pt instead of plain humanv0")
    ap.add_argument("--init_w_dump", default="", help="train --init without a saved CosFace W: W <- class means of "
                                                       "this kgid dump dir (dump_z/nv of the --init model)")
    ap.add_argument("--pair", action="store_true", help="batches of same-player game pairs; extra CosFace loss on "
                                                        "each pair's mean embedding (consult 6/7: kgid2)")
    ap.add_argument("--pair_w", type=float, default=1.0)
    ap.add_argument("--fox", action="store_true", help="also train on Fox account rows (group 7)")
    ap.add_argument("--fox_classes", type=int, default=0, help="--fox: only the first k Fox classes (0 = all)")
    ap.add_argument("--pol_feat", action="store_true", help="residual pol_head gets [at_prev, at - E_p0[h]] (zero-init)")
    ap.add_argument("--w_lr", type=float, default=0.0, help="CosFace W lr (0 = same as --head_lr)")
    ap.add_argument("--max_turn", type=int, default=0, help="truncate games to turns < max_turn (e.g. 120 for opening specialist)")
    ap.add_argument("--ckpt_min", type=float, default=10.0, help="save resumable ckpt.pt every this many minutes")
    a = ap.parse_args()
    assert not a.pair or (a.games % 2 == 0 and a.chunk % 2 == 0)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(a.seq)
    moves, group, player = d["moves"], d["group"], d["player"]
    if a.max_turn and a.max_turn < moves.shape[1]:
        moves = moves.copy()
        moves[:, a.max_turn:] = KG.PAD
        print(f"max_turn={a.max_turn}: truncated moves to turns 0..{a.max_turn - 1}", flush=True)
    black = d["own"] == 0
    h1 = dict(np.load(a.h1))
    h1_rows = np.unique(np.concatenate([h1[f"fold{i}_{k}"] for i in range(4) for k in ("cand", "query")]))
    mrows = KG.meta_rows(a.kgpy, dev)

    # labels: half A as given, half B players get new classes; group 1 and --exclude rows never trained on
    label = d["label"].astype(np.int64).copy()
    n_classes = int(d["n_classes"])
    b = np.flatnonzero(group == 2)
    _, inv = np.unique(player[b], return_inverse=True)
    label[b] = n_classes + inv
    label[group >= 3] = -1
    label[group == 1] = -1
    if a.fox:
        fr = np.flatnonzero(group == FOX_GROUP)
        fl = d["label"][fr].astype(np.int64)
        if a.fox_classes:
            keep = fl < fl.min() + a.fox_classes
            fr, fl = fr[keep], fl[keep]
        assert len(fr) and fl.max() < n_classes and fl.min() > d["label"][group == 0].max()
        label[fr] = fl
        print(f"fox: {len(np.unique(fl))} classes, {len(fr)} games", flush=True)
    if a.use_eval:  # final model (as embed3 v3bf): eval players get their own classes
        ev = np.flatnonzero(group == 1)
        _, inv = np.unique(player[ev], return_inverse=True)
        label[ev] = label.max() + 1 + inv
    if a.use_cand:  # final model: each pub2 / priv2 candidate's 10 contiguous games = one class (never query games)
        for gid in (3, 5):
            r = np.flatnonzero(group == gid)
            label[r] = label.max() + 1 + (r - r[0]) // 10
    if a.exclude:
        label[np.load(a.exclude)] = -1
    assert (label[h1_rows] < 0).all() or not a.exclude
    train_rows = np.flatnonzero(label >= 0)
    if a.max_train:
        train_rows = np.random.default_rng(0).choice(train_rows, a.max_train, replace=False)
    _, label_c = np.unique(label[train_rows], return_inverse=True)  # compact class ids
    lab = np.full(len(label), -1, np.int64)
    lab[train_rows] = label_c
    n_cls = int(label_c.max()) + 1

    model = KGId(KG.load_kg(a.ckpt, a.kgpy, "cpu"), freeze=a.freeze, pol_feat=a.pol_feat).to(dev).to(memory_format=torch.channels_last)
    if a.init and a.cmd == "train":  # continue from an earlier kgid run (trunk + projection head; CosFace W re-learned)
        sd0 = torch.load(a.init, map_location=dev)
        sd_m = {k.removeprefix("_orig_mod."): v for k, v in sd0["model"].items()}
        if a.pol_feat:
            missing, _ = model.load_state_dict(sd_m, strict=False)
            print(f"init trunk+head from {a.init} (step {sd0['step']}, new pol_head/pol: {len(missing)} tensors)", flush=True)
        else:
            model.load_state_dict(sd_m)
            print(f"init from {a.init} (step {sd0['step']})", flush=True)
    fwd = model if a.no_compile else torch.compile(model)

    n_short = [0]  # games whose --keeps window had fewer than K own turns (filled with repeats)

    def own_turns(r, K, keeps, seed):
        """[len(r), K] sorted own turns per game for --keeps first / late."""
        n_turns = (moves[r] != KG.PAD).sum(1)
        rng = np.random.default_rng(seed)
        out = np.empty((len(r), K), np.int32)
        for g in range(len(r)):
            own = np.arange(0 if black[r[g]] else 1, n_turns[g], 2)
            if keeps == "first":
                pool = own[:K]
            else:
                pool = own[a.late_from:] if len(own) > a.late_from else own[-K:]  # too short: its last own turns
            if len(pool) < K:
                n_short[0] += 1
                pick = np.concatenate([pool, rng.choice(pool, K - len(pool))])
            else:
                pick = pool if keeps == "first" else rng.choice(pool, K, replace=False)
            out[g] = np.sort(pick)
        return out

    @torch.no_grad()
    def positions(built):
        """kg_build output [G, K, ...] -> per-position head outputs [G * K, 256] (float32, not normalised)."""
        arrs = [torch.from_numpy(np.ascontiguousarray(x.reshape(-1, *x.shape[2:]))).to(dev) for x in built]
        board, mv, prev, ko, tn = arrs
        zs = []
        for i in range(0, len(mv), a.ebs):
            s = slice(i, i + a.ebs)
            n = len(mv[s])
            sp, gl, me = KG.kg_inputs(board[s], prev[s], ko[s], tn[s], mrows)
            m = mv[s]
            p0 = prev[s, 0]
            if n < a.ebs:  # fixed shape for the compiled graph
                p = a.ebs - n
                sp, gl, me = (torch.cat([t, t[:1].expand(p, *t.shape[1:])]) for t in (sp, gl, me))
                m = torch.cat([m, m[:1].expand(p)])
                p0 = torch.cat([p0, p0[:1].expand(p)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zs.append(fwd(sp.contiguous(memory_format=torch.channels_last), gl, me, m, p0)[:n].float())
        return torch.cat(zs)

    @torch.no_grad()
    def embed(rows, K, seed=12345, keeps="rand"):
        """rows -> L2-normalised game embeddings [len(rows), 256] (mean over K own positions)."""
        was = model.training
        model.eval()
        res = []
        for g0 in range(0, len(rows), 2000):
            r = rows[g0:g0 + 2000]
            built = (KG.kg_build(moves[r], black[r], K, seed=seed, side="own") if keeps == "rand"
                     else KG.kg_build_keeps(moves[r], own_turns(r, K, keeps, seed + g0)))
            z = positions(built).view(len(r), K, -1).mean(1)
            res.append(F.normalize(z, dim=-1).cpu().numpy())
        model.train(was)
        return np.concatenate(res)

    if a.cmd == "dump":
        dump(a, out, model, positions, moves, black, h1, h1_rows)
        return

    if a.cmd == "embed":
        sd = torch.load(out / "best.pt", map_location=dev)
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd["model"].items()})
        rows = np.unique(np.concatenate([h1_rows, np.flatnonzero(group == 1),
                                         np.flatnonzero((group >= 3) & (group != FOX_GROUP))]))
        if a.h1_only:  # quick dev check while training continues
            rows = h1_rows
        t0 = time.time()
        emb = embed(rows, a.embed_k, seed=a.embed_seed, keeps=a.keeps)
        np.savez_compressed(out / a.emb_name, rows=rows, emb=emb.astype(np.float16), step=sd["step"])
        sc = h1_score(dict(zip(rows, emb)), h1)
        print(f"embedded {len(rows)} rows (K {a.embed_k}, keeps {a.keeps}, short {n_short[0]}) in "
              f"{time.time() - t0:.0f}s; H1 emb-only {sc}", flush=True)
        return

    head = CosFace(256, n_cls, m=a.margin).to(dev)
    if a.init:
        sd0 = torch.load(a.init, map_location=dev)
        if "cosface" in sd0 and sd0["cosface"]["W"].shape[0] == n_cls:
            head.load_state_dict(sd0["cosface"])
            print("CosFace W loaded from --init", flush=True)
        elif a.init_w_dump:
            t = time.time()
            head.W.data.copy_(torch.from_numpy(w_from_dump(Path(a.init_w_dump), train_rows, lab[train_rows], n_cls)))
            print(f"CosFace W from {a.init_w_dump} class means ({time.time() - t:.0f}s)", flush=True)
    trunk_p = [p for p in model.blocks[a.freeze:].parameters()] + list(model.norm_trunkfinal.parameters())
    head_p = list(model.head.parameters()) + (list(model.pol_head.parameters()) if a.pol_feat else [])
    w_p = list(head.parameters())
    opt = torch.optim.AdamW([
        {"params": trunk_p, "lr": a.lr},
        {"params": head_p, "lr": a.head_lr},
        {"params": w_p, "lr": a.w_lr or a.head_lr, "weight_decay": 0.0},
    ], weight_decay=a.wd)
    def epoch_perm(ep):
        rng = np.random.default_rng(a.seed * 100 + ep)
        r = rng.permutation(train_rows)
        if not a.pair:
            return r
        r = r[np.argsort(lab[r], kind="stable")]  # grouped by class, shuffled within
        cnt = np.bincount(lab[r], minlength=n_cls)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        pos = np.arange(len(r)) - np.repeat(start, cnt)
        pairs = r[pos < np.repeat(cnt // 2 * 2, cnt)].reshape(-1, 2)  # same-player pairs (odd game dropped)
        return pairs[rng.permutation(len(pairs))].ravel()

    perms = {ep: epoch_perm(ep) for ep in range(a.epochs)}
    chunks = [(ep, j) for ep in range(a.epochs) for j in range(math.ceil(len(perms[ep]) / a.chunk))]
    spe = sum(min(a.chunk, len(perms[0]) - j * a.chunk) // a.games for e, j in chunks if e == 0)
    total = spe * a.epochs if not a.max_steps else a.max_steps
    warm = max(1, min(2000, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    print(f"train games {len(train_rows)} classes {n_cls}; H1 rows {len(h1_rows)}; "
          f"trainable {sum(p.numel() for p in trunk_p + head_p) / 1e6:.1f}M; {spe} steps/epoch, {total} total",
          flush=True)

    def evaluate():
        t = time.time()
        sc = h1_score(dict(zip(h1_rows, embed(h1_rows, a.eval_k))), h1)
        return sc | {"eval_sec": round(time.time() - t)}

    ready = {}

    def prep(k):
        ep, j = chunks[k]
        r = perms[ep][j * a.chunk:(j + 1) * a.chunk]
        arrs = KG.kg_build(moves[r], black[r], a.K, seed=1000 + a.seed * 1000 + ep * 100 + j, side="own")
        ready[k] = arrs + [lab[r]]

    import os
    import signal

    ck_p = out / "ckpt.pt"
    k0, step, best, log = 0, 0, -1.0, []
    if ck_p.exists():
        ck = torch.load(ck_p, map_location=dev, weights_only=False)
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
        head.load_state_dict(ck["cosface"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        k0, step, best, log = ck["k"], ck["step"], ck["best"], ck["log"]
        print(f"resumed from ckpt.pt at chunk {k0}/{len(chunks)} step {step} (best {best:.4f})", flush=True)

    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))

    def save_ckpt(k_next):
        torch.save({"model": model.state_dict(), "cosface": head.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "k": k_next, "step": step, "best": best, "log": log,
                    "args": vars(a)}, out / "ckpt.tmp.pt")
        os.replace(out / "ckpt.tmp.pt", ck_p)

    if k0 < len(chunks):
        prep(k0)
    tl = ta = nl = 0.0
    n_skip = 0
    t0 = time.time()
    t_ck = time.time()
    done = False
    for k in range(k0, len(chunks)):
        ep, j = chunks[k]
        board, mv, prev, ko, tn, y = (torch.from_numpy(np.ascontiguousarray(x)).to(dev) for x in ready.pop(k))
        th = threading.Thread(target=prep, args=(k + 1,)) if k + 1 < len(chunks) else None
        if th:
            th.start()
        G = len(y)
        if a.pair:  # keep each (2i, 2i+1) same-player pair together
            pp = torch.randperm(G // 2, device=dev)
            perm = torch.stack([2 * pp, 2 * pp + 1], 1).ravel()
        else:
            perm = torch.randperm(G, device=dev)
        for i in range(G // a.games):
            gi = perm[i * a.games:(i + 1) * a.games]
            fl = lambda x: x[gi].reshape(-1, *x.shape[2:])
            pr_f = fl(prev)
            sp, gl, me = KG.kg_inputs(fl(board), pr_f, fl(ko), fl(tn), mrows)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zp = fwd(sp.contiguous(memory_format=torch.channels_last), gl, me, fl(mv), pr_f[:, 0])
            z = F.normalize(zp.float().view(a.games, a.K, -1).mean(1), dim=-1)
            loss, acc = head(z, y[gi])
            if a.pair:
                l2, _ = head(F.normalize(z.view(-1, 2, z.shape[1]).mean(1), dim=-1), y[gi][::2])
                loss = loss + a.pair_w * l2
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                n_skip += 1
                continue
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(trunk_p + head_p, 1.0)
            if not torch.isfinite(gn):
                n_skip += 1
                continue
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                tl, ta, nl = tl + loss.item(), ta + acc.item(), nl + 1
            if step % 1000 == 0:
                el = time.time() - t0
                print(f"  ep {ep + 1} step {step}/{total} loss {tl / max(nl, 1):.3f} acc {ta / max(nl, 1):.3f} "
                      f"skip {n_skip} {el:.0f}s {step * a.games * a.K / el:.0f} pos/s", flush=True)
            if step % a.eval_every == 0 or step == total:
                rec = {"step": step, "epoch": round(step / spe, 2), "loss": round(tl / max(nl, 1), 4),
                       "train_acc": round(ta / max(nl, 1), 3), "sec": round(time.time() - t0), **evaluate()}
                tl = ta = nl = 0.0
                log.append(rec)
                print(json.dumps(rec), flush=True)
                (out / "log.json").write_text(json.dumps(log, indent=1))
                if rec["score"] > best or a.save_last:  # final model (H1 trained on): keep the latest
                    best = rec["score"]
                    torch.save({"model": model.state_dict(), "cosface": head.state_dict(), "args": vars(a),
                                "step": step}, out / "best.pt")
                save_ckpt(k + 1)
                t_ck = time.time()
            if stop[0] or step >= total:
                done = True
                break
        del board, mv, prev, ko, tn, y
        if th:
            th.join()
        if stop[0]:
            save_ckpt(k + 1)
            print(f"stopped at chunk {k + 1} step {step} (SIGTERM); rerun to continue", flush=True)
            return
        if time.time() - t_ck > a.ckpt_min * 60:
            save_ckpt(k + 1)
            t_ck = time.time()
        if done:
            break
    print(f"done; best H1 emb-only {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
