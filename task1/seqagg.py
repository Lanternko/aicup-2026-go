"""Task 1 sequence aggregation over the kgid per-position dump (E-125; Fable consult 6, 3.3; GPU box, Task 2 dir).

    python seqagg.py train --seq ../aicup-go-task1/task1v2_seq.npz --exclude ../aicup-go-task1/excl_H1_rows.npy \
        --h1 H1_folds.npz --dump runs/kgid1 --out runs/seqagg0
    python seqagg.py embed ... --out runs/seqagg0          # -> runs/seqagg0/emb.npz (H1 + group 1 + test rows)

kgid's game embedding is the plain mean of K own-position vectors. seqagg replaces the mean with a small
Transformer over the K vectors (+ turn number, colour and the move played), then attentive statistics pooling
(weighted mean + std), so it can learn which positions (opening, fights, endgame ...) say most about the player.

The output is a residual on top of the kgid mean: emb = normalize(alpha * mean_dir + head(pool)) with the head's
last layer zero-initialised, so step 0 reproduces kgid exactly (the H1 baseline is printed before training).
CosFace W starts at the training players' kgid class means (--init_w) so the head doesn't learn against random W.

Training rows / labels exactly as kgid (half A labels, half B players as new classes, minus the H1 players);
group 1 (eval players) is never trained on. Augmentation: each training game keeps a random subset of its valid
positions (--keep_min .. all). H1 is scored (embedding only, K = all valid) every epoch; best.pt keeps the best.

Resumable (gq spec 6.5): ckpt.pt every --ckpt_min minutes and at epoch end; SIGTERM saves and exits; rerunning the
same command continues mid-epoch (the epoch permutation comes from --seed + epoch).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RANK_W = np.exp(-np.arange(5))
FOX_GROUP = 7  # task1.foxacct merge
N_TOK, MAX_TURN = 363, 256


def h1_score(E: np.ndarray, h1: dict) -> dict:
    """E: [N_rows, D] (indexed by seq row). Embedding-only score on the 4 H1 folds (as kgid.h1_score)."""
    res = []
    for i in range(4):
        def means(rows, owner):
            X = E[rows].astype(np.float64)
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


def asym(E: np.ndarray, h1: dict, i: int) -> dict:
    """Consult 9 action 3: median cosine of a candidate game to its own prototype without it (leave-one-out) and of a
    query game to its truth's prototype (centred on the fold's candidate mean). Transduction should not open a gap."""
    cr, co = h1[f"fold{i}_cand"], h1[f"fold{i}_cand_owner"]
    qr, qo = h1[f"fold{i}_query"], h1[f"fold{i}_query_owner"]
    Xc = E[cr].astype(np.float64)
    mu = Xc.mean(0)
    Xc, Xq = Xc - mu, E[qr].astype(np.float64) - mu
    n = co.max() + 1
    sums = np.zeros((n, Xc.shape[1]))
    np.add.at(sums, co, Xc)
    cnt = np.bincount(co, minlength=n)
    nrm = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)
    loo = (sums[co] - Xc) / (cnt[co] - 1)[:, None]
    qt = (nrm(Xq) * nrm(sums[h1[f"fold{i}_truth"][qo]] / cnt[h1[f"fold{i}_truth"][qo], None])).sum(1)
    return {"cand_loo": round(float(np.median((nrm(Xc) * nrm(loo)).sum(1))), 4),
            "query_truth": round(float(np.median(qt)), 4)}


class CosFace(nn.Module):
    def __init__(self, dim, n_classes, s=30.0, m=0.2, sub_k=1):
        super().__init__()
        self.sub_k = sub_k
        self.n_classes = n_classes
        self.W = nn.Parameter(torch.randn(n_classes * sub_k, dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, z, y):
        if self.sub_k == 1:
            cos = z @ F.normalize(self.W, dim=-1).T
        else:
            cos_all = z @ F.normalize(self.W, dim=-1).T  # [B, C*K]
            cos = cos_all.view(z.shape[0], self.n_classes, self.sub_k).max(-1).values
        logits = self.s * (cos - self.m * F.one_hot(y, cos.shape[1]))
        return F.cross_entropy(logits, y), (cos.argmax(1) == y).float().mean()


class SeqAgg(nn.Module):
    def __init__(self, zdim=256, d=256, layers=4, heads=8, ff=1024, out=256, drop=0.1, alpha=1.0, use_tok=True,
                 att_heads=1, use_geo=False, arch="tf"):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(zdim), nn.Linear(zdim, d))
        self.turn = nn.Embedding(MAX_TURN, d)
        self.tok = nn.Embedding(N_TOK, d)
        self.col = nn.Embedding(2, d)
        self.use_geo = use_geo
        self.arch = arch
        if use_geo:
            self.line_emb = nn.Embedding(11, d)   # 0..9 = min dist to edge, 10 = pass/pad
            self.zone_emb = nn.Embedding(4, d)    # 0=corner, 1=side, 2=center, 3=pass/pad
            self.dist_emb = nn.Embedding(12, d)   # distance to opponent's previous move (0=none, 1..8, 9..11 buckets)
            self.hd_emb = nn.Embedding(2, d)      # handicap 0/1
        if arch == "gru":
            # Diverse inductive bias: local Conv1D (k=3,5) + stacked BiGRU for sequential move-to-move transitions
            self.conv = nn.Sequential(
                nn.Conv1d(d, d, kernel_size=3, padding=1, groups=4),
                nn.GELU(),
                nn.Conv1d(d, d, kernel_size=3, padding=1, groups=4),
            )
            self.gru = nn.GRU(d, d // 2, num_layers=layers, batch_first=True,
                              dropout=drop if layers > 1 else 0.0, bidirectional=True)
        else:
            layer = nn.TransformerEncoderLayer(d, heads, ff, drop, activation="gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.att_heads = att_heads
        self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, att_heads))
        self.head = nn.Sequential(nn.LayerNorm(2 * att_heads * d), nn.Linear(2 * att_heads * d, d),
                                  nn.GELU(), nn.Linear(d, out))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.alpha = alpha
        self.use_tok = use_tok

    def forward(self, z, turn, tok, col, mask, prev_tok=None, hd=None):
        """z [B,K,zdim] raw kgid position vectors; turn/tok [B,K] long; col [B] long; mask [B,K] bool (True = keep).
        Returns L2-normalised [B,out]."""
        m = mask.float()[..., None]
        n = m.sum(1).clamp(min=1)
        base = F.normalize((z * m).sum(1) / n, dim=-1)  # kgid embedding (mean of kept positions)
        h = self.inp(z) + self.turn(turn) + self.col(col)[:, None]
        if self.use_tok:
            h = h + self.tok(tok)
        if self.use_geo:
            valid_mv = tok < 361
            y, x = tok // 19, tok % 19
            dy_e = torch.minimum(y, 18 - y)
            dx_e = torch.minimum(x, 18 - x)
            line = torch.where(valid_mv, torch.minimum(dy_e, dx_e), torch.full_like(tok, 10))
            in_c = (dy_e <= 4) & (dx_e <= 4)
            in_s = ((dy_e <= 4) | (dx_e <= 4)) & ~in_c
            zone = torch.where(~valid_mv, torch.full_like(tok, 3),
                               torch.where(in_c, torch.zeros_like(tok),
                                           torch.where(in_s, torch.ones_like(tok), torch.full_like(tok, 2))))
            valid_p = valid_mv & (prev_tok < 361) & (turn > 0)
            py, px = prev_tok // 19, prev_tok % 19
            md = (y - py).abs() + (x - px).abs()
            db = torch.where(~valid_p, torch.zeros_like(md),
                             torch.where(md <= 8, md.clamp(min=1),
                                         torch.where(md <= 12, torch.full_like(md, 9),
                                                     torch.where(md <= 18, torch.full_like(md, 10),
                                                                 torch.full_like(md, 11)))))
            h = h + self.line_emb(line) + self.zone_emb(zone) + self.dist_emb(db) + self.hd_emb(hd)[:, None]
        if self.arch == "gru":
            h_m = h * mask.float()[..., None]
            h = h_m + self.conv(h_m.transpose(1, 2)).transpose(1, 2) * mask.float()[..., None]
            h, _ = self.gru(h)
            h = self.norm(h)
        else:
            h = self.norm(self.enc(h, src_key_padding_mask=~mask))
        if self.att_heads == 1:
            a = self.att(h).squeeze(-1).float().masked_fill(~mask, -1e4)
            w = torch.softmax(a, 1)[..., None]
            mu = (w * h).sum(1)
            sd = ((w * h * h).sum(1) - mu * mu).clamp(min=1e-5).sqrt()
            feat = torch.cat([mu, sd], 1)
        else:
            # Multi-head attentive statistics pooling: [B, K, H]
            a = self.att(h).float().masked_fill(~mask[..., None], -1e4)
            w = torch.softmax(a, 1)  # [B, K, H]
            hf = h.float()
            mu = torch.einsum("bkh,bkd->bhd", w, hf)
            mu2 = torch.einsum("bkh,bkd->bhd", w, hf * hf)
            sd = (mu2 - mu * mu).clamp(min=1e-5).sqrt()
            feat = torch.cat([mu.flatten(1), sd.flatten(1)], 1)
        return F.normalize(self.alpha * base + self.head(feat.to(h.dtype)).float(), dim=-1)


class Data:
    """Batches from the dump memmaps (+ the move token at each dumped turn)."""

    def __init__(self, dump: Path, moves, own, hd=None):
        self.Z = np.load(dump / "dump_z.npy", mmap_mode="r")
        self.TU = np.load(dump / "dump_turns.npy", mmap_mode="r")
        self.NV = np.load(dump / "dump_nv.npy")
        self.moves, self.own = moves, own
        self.hd = (hd > 0).astype(np.int64) if hd is not None else np.zeros(len(own), np.int64)
        self.K = self.Z.shape[1]

    def get(self, rows):
        """Batch in the given row order (read sorted for sequential-ish I/O, then put back)."""
        order = np.argsort(rows, kind="stable")
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        rows = rows[order]
        z = np.ascontiguousarray(self.Z[rows])
        tu = np.asarray(self.TU[rows]).astype(np.int64)
        mv_r = self.moves[rows]
        tok = np.take_along_axis(mv_r, tu, 1).astype(np.int64)
        pt = np.take_along_axis(mv_r, np.maximum(tu - 1, 0), 1).astype(np.int64)
        return (rows[inv], z[inv], tu[inv], tok[inv], self.own[rows].astype(np.int64)[inv],
                self.NV[rows].astype(np.int64)[inv], pt[inv], self.hd[rows][inv])


class Loader:
    """Background-thread prefetch of host batches (memmap reads release the GIL in the page-fault memcpy)."""

    def __init__(self, data, batches, n_threads=6, depth=8):
        from concurrent.futures import ThreadPoolExecutor
        self.ex = ThreadPoolExecutor(n_threads)
        self.it = iter(batches)
        self.q = []
        self.data = data
        for _ in range(depth):
            self._push()

    def _push(self):
        b = next(self.it, None)
        if b is not None:
            self.q.append(self.ex.submit(self.data.get, b))

    def __iter__(self):
        return self

    def __next__(self):
        if not self.q:
            self.ex.shutdown()
            raise StopIteration
        f = self.q.pop(0)
        self._push()
        return f.result()


def to_dev(batch, dev, keep_min=0, gen=None, turn_range=None):
    rows, z, tu, tok, col, nv, pt, hd = batch
    z = torch.from_numpy(z).to(dev, non_blocking=True)
    tu, tok = torch.from_numpy(tu).to(dev), torch.from_numpy(tok).to(dev)
    col, nv = torch.from_numpy(col).to(dev), torch.from_numpy(nv).to(dev)
    pt, hd = torch.from_numpy(pt).to(dev), torch.from_numpy(hd).to(dev)
    K = z.shape[1]
    nv = nv.clamp(min=1)  # nv==0 never happens in the dump, but keep one position so the mask is never empty
    mask = torch.arange(K, device=dev)[None] < nv[:, None]
    if keep_min:  # random subset: keep k ~ U[min(keep_min, nv), nv] of the valid positions
        lo = torch.minimum(nv, torch.full_like(nv, keep_min))
        k = lo + (torch.rand(len(nv), device=dev, generator=gen) * (nv - lo + 1)).long().clamp(max=nv - lo)
        r = torch.rand(len(nv), K, device=dev, generator=gen).masked_fill(~mask, 2.0)
        rank = r.argsort(1).argsort(1)
        mask = rank < k[:, None]
    if turn_range:  # diagnostic: only positions at game turns [lo, hi); games with none there keep all positions
        m2 = mask & (tu >= turn_range[0]) & (tu < turn_range[1])
        mask = torch.where(m2.any(1, keepdim=True), m2, mask)
    return rows, z.float(), tu.clamp(max=MAX_TURN - 1), tok.clamp(max=N_TOK - 1), col, mask, pt.clamp(max=N_TOK - 1), hd


@torch.no_grad()
def embed_rows(model, data, rows, dev, bs=1024, base_only=False, turn_range=None):
    model.eval()
    out = np.zeros((len(rows), 256), np.float32)
    order = np.argsort(rows)
    srt = rows[order]
    batches = [srt[i:i + bs] for i in range(0, len(srt), bs)]
    pos = 0
    for b in Loader(data, batches):
        _, z, tu, tok, col, mask, pt, hd = to_dev(b, dev, turn_range=turn_range)
        if base_only:
            m = mask.float()[..., None]
            e = F.normalize((z * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = model(z, tu, tok, col, mask, prev_tok=pt, hd=hd)
        out[order[pos:pos + len(z)]] = e.float().cpu().numpy()
        pos += len(z)
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "embed"])
    ap.add_argument("--seq", required=True)
    ap.add_argument("--h1", required=True)
    ap.add_argument("--exclude", default="", help="seq rows never trained on (H1 players); empty = final model")
    ap.add_argument("--dump", required=True, help="dir with dump_{z,turns,nv}.npy (kgid dump)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of the kgid mean direction in the output")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w_lr", type=float, default=1e-3, help="CosFace W")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--keep_min", type=int, default=16, help="augmentation: min kept positions per game (0 = all)")
    ap.add_argument("--no_init_w", action="store_true", help="random CosFace W instead of kgid class means")
    ap.add_argument("--ckpt_min", type=float, default=8.0)
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test: stop the run after this many steps")
    ap.add_argument("--max_train", type=int, default=0, help="smoke test: subsample training games")
    ap.add_argument("--use_eval", action="store_true", help="final: also train on group 1 (eval players)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cand_fold", type=int, default=-1,
                    help="action 3 stage 1: this H1 fold's candidate games become extra classes (transduction sim)")
    ap.add_argument("--cand_rep", type=int, default=1, help="candidate games appear this many times per epoch")
    ap.add_argument("--save_last", action="store_true", help="best.pt = last epoch (no H1 epoch picking, consult 7)")
    ap.add_argument("--pair", action="store_true", help="batches of same-player game pairs + CosFace on pair means")
    ap.add_argument("--pair_w", type=float, default=1.0)
    ap.add_argument("--no_tok", action="store_true", help="ablation: no move-token embedding")
    ap.add_argument("--class_frac", type=float, default=1.0, help="scaling curve: train on this fraction of classes")
    ap.add_argument("--game_frac", type=float, default=1.0, help="scaling curve: this fraction of each class's games")
    ap.add_argument("--sub_seed", type=int, default=123)
    ap.add_argument("--fox", action="store_true", help="E-136: also train on the Fox account rows (group 7)")
    ap.add_argument("--fox_classes", type=int, default=0, help="--fox: only the first k Fox classes (0 = all)")
    ap.add_argument("--turn_range", type=int, nargs=2, default=None, help="embed: only positions at turns [lo, hi)")
    ap.add_argument("--base_only", action="store_true", help="embed: plain kgid mean instead of the model")
    ap.add_argument("--emb_name", default="emb.npz")
    ap.add_argument("--init", default="", help="fine-tune: load model weights from this checkpoint (e.g. fox44k/best.pt)")
    ap.add_argument("--geo", action="store_true", help="add symmetry-invariant geometry embeddings (edge line, zone, dist to prev, hd)")
    ap.add_argument("--att_heads", type=int, default=1, help="number of attentive statistics pooling heads")
    ap.add_argument("--arch", choices=["tf", "gru"], default="tf", help="sequence encoder architecture")
    ap.add_argument("--sub_k", type=int, default=1, help="Sub-Center CosFace: number of sub-centers per class (3 for noisy Fox)")
    ap.add_argument("--dev", default="cuda", help="embed diagnostics can run on cpu")
    a = ap.parse_args()
    assert not a.pair or a.bs % 2 == 0
    torch.manual_seed(a.seed)
    dev = a.dev
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(a.seq)
    moves, group, player, own = d["moves"], d["group"], d["player"], d["own"]
    hd_arr = d["hd"] if "hd" in d.files else None
    h1 = dict(np.load(a.h1))
    h1_rows = np.unique(np.concatenate([h1[f"fold{i}_{k}"] for i in range(4) for k in ("cand", "query")]))
    data = Data(Path(a.dump), moves, own, hd=hd_arr)
    assert len(data.NV) == len(moves)

    label = d["label"].astype(np.int64).copy()  # as kgid.main
    n_classes = int(d["n_classes"])
    b = np.flatnonzero(group == 2)
    _, inv = np.unique(player[b], return_inverse=True)
    label[b] = n_classes + inv
    label[group >= 3] = -1
    label[group == 1] = -1
    if a.fox:  # E-136: Fox accounts (group 7, task1.foxacct merge) keep their seq labels (n_classes is past them)
        fr = np.flatnonzero(group == FOX_GROUP)
        fl = d["label"][fr].astype(np.int64)
        if a.fox_classes:  # classes are in random order: the first k are a random subset
            keep = fl < fl.min() + a.fox_classes
            fr, fl = fr[keep], fl[keep]
        assert len(fr) and fl.max() < n_classes and fl.min() > d["label"][group == 0].max()
        label[fr] = fl
        print(f"fox: {len(np.unique(fl))} classes, {len(fr)} games", flush=True)
    if a.use_eval:
        ev = np.flatnonzero(group == 1)
        _, inv = np.unique(player[ev], return_inverse=True)
        label[ev] = label.max() + 1 + inv
    if a.exclude:
        label[np.load(a.exclude)] = -1
    cand_rows = np.zeros(0, np.int64)
    if a.cand_fold >= 0:  # only read folds[cand_fold] afterwards: fold i's candidates are other folds' queries
        cand_rows = h1[f"fold{a.cand_fold}_cand"]
        label[cand_rows] = label.max() + 1 + h1[f"fold{a.cand_fold}_cand_owner"]
    assert (label[np.setdiff1d(h1_rows, cand_rows)] < 0).all() or not a.exclude
    train_rows = np.flatnonzero(label >= 0)
    if a.max_train:
        train_rows = np.sort(np.random.default_rng(0).choice(train_rows, a.max_train, replace=False))
    if a.class_frac < 1 or a.game_frac < 1:
        r = np.random.default_rng(a.sub_seed)
        cls = np.unique(label[train_rows])
        keep_c = set(r.choice(cls, max(1, round(len(cls) * a.class_frac)), replace=False).tolist())
        tr = train_rows[np.isin(label[train_rows], list(keep_c))]
        if a.game_frac < 1:  # same classes, fewer games each (at least 2)
            lt = label[tr]
            tr = np.concatenate([r.permutation(tr[lt == c])[:max(2, round(int((lt == c).sum()) * a.game_frac))]
                                 for c in sorted(keep_c)])
        print(f"subsample: {len(keep_c)}/{len(cls)} classes, {len(tr)}/{len(train_rows)} games", flush=True)
        train_rows = np.sort(tr)
    _, label_c = np.unique(label[train_rows], return_inverse=True)
    lab = np.full(len(label), -1, np.int64)
    lab[train_rows] = label_c
    n_cls = int(label_c.max()) + 1
    emb_rows = np.unique(np.concatenate([h1_rows, np.flatnonzero((group == 1) | ((group >= 3) & (group != FOX_GROUP)))]))

    model = SeqAgg(d=a.d, layers=a.layers, ff=4 * a.d, drop=a.drop, alpha=a.alpha,
                   use_tok=not a.no_tok, att_heads=a.att_heads, use_geo=a.geo, arch=a.arch).to(dev)

    if a.cmd == "embed":
        ck = torch.load(out / "best.pt", map_location=dev)
        model.load_state_dict(ck["model"])
        er = h1_rows if a.turn_range or a.base_only else emb_rows  # diagnostics: H1 only
        if a.turn_range:
            nv, tu = data.NV[er], np.asarray(data.TU[er])
            inr = ((tu >= a.turn_range[0]) & (tu < a.turn_range[1]) & (np.arange(tu.shape[1])[None] < nv[:, None]))
            print(f"turns {a.turn_range}: {inr.any(1).mean():.3f} of H1 games have positions there "
                  f"(mean {inr.sum(1)[inr.any(1)].mean():.1f}); the rest keep all positions", flush=True)
        E = embed_rows(model, data, er, dev, base_only=a.base_only, turn_range=a.turn_range)
        Eall = np.zeros((len(moves), 256), np.float32)
        Eall[er] = E
        print(f"H1 emb-only ({'kgid mean' if a.base_only else 'best.pt'}, epoch {ck['epoch']}, turns {a.turn_range}): "
              f"{h1_score(Eall, h1)}", flush=True)
        np.savez_compressed(out / a.emb_name, rows=er, emb=E.astype(np.float16), epoch=ck["epoch"])
        print(f"wrote {out / a.emb_name} ({len(er)} rows)", flush=True)
        return

    head = CosFace(256, n_cls, m=a.margin, sub_k=a.sub_k).to(dev)

    def epoch_perm(ep):
        rng = np.random.default_rng(a.seed * 1000 + ep)
        r = rng.permutation(np.concatenate([train_rows, np.repeat(cand_rows, max(a.cand_rep - 1, 0))]))
        if not a.pair:
            return r
        r = r[np.argsort(lab[r], kind="stable")]  # grouped by class, shuffled within
        cnt = np.bincount(lab[r], minlength=n_cls)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        pos = np.arange(len(r)) - np.repeat(start, cnt)
        pairs = r[pos < np.repeat(cnt // 2 * 2, cnt)].reshape(-1, 2)
        return pairs[rng.permutation(len(pairs))].ravel()

    steps_per_epoch = len(epoch_perm(0)) // a.bs
    total = steps_per_epoch * a.epochs
    warm = min(500, total // 20)
    params = list(model.parameters())
    opt = torch.optim.AdamW([{"params": params, "lr": a.lr, "weight_decay": a.wd},
                             {"params": head.parameters(), "lr": a.w_lr, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    print(f"train rows {len(train_rows)}, classes {n_cls}, params {sum(p.numel() for p in params) / 1e6:.2f}M, "
          f"{steps_per_epoch} steps/epoch x {a.epochs}", flush=True)

    ck_p = out / "ckpt.pt"
    ep0, step0, best, log = 0, 0, -1.0, []
    if ck_p.exists():
        ck = torch.load(ck_p, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]), head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        ep0, step0, best, log = ck["epoch"], ck["step"], ck["best"], ck["log"]
        print(f"resumed at epoch {ep0} step {step0} (best {best:.4f})", flush=True)
    else:
        if a.init:
            ck0 = torch.load(a.init, map_location=dev, weights_only=False)
            model.load_state_dict(ck0["model"])
            print(f"loaded init model from {a.init} (epoch {ck0.get('epoch', '?')})", flush=True)
        Eall = np.zeros((len(moves), 256), np.float32)
        Eall[h1_rows] = embed_rows(model, data, h1_rows, dev, base_only=not bool(a.init))
        rec0 = h1_score(Eall, h1)
        if a.cand_fold >= 0:
            rec0["asym"] = asym(Eall, h1, a.cand_fold)
        print(f"H1 baseline ({'init model' if a.init else 'kgid mean'}, all valid positions): {rec0}", flush=True)
        if not a.no_init_w:  # W <- class means of the training games
            t0 = time.time()
            Etr = embed_rows(model, data, train_rows, dev, base_only=not bool(a.init))
            W = np.zeros((n_cls, 256), np.float64)
            np.add.at(W, label_c, Etr)
            W_n = (W / np.linalg.norm(W, axis=1, keepdims=True)).astype(np.float32)
            if a.sub_k == 1:
                head.W.data.copy_(torch.from_numpy(W_n))
            else:
                # Init sub-centers around class mean with small random perturbation so sub-centers specialize
                rng_w = np.random.default_rng(a.seed + 999)
                W_sub = np.repeat(W_n[:, None, :], a.sub_k, axis=1) + rng_w.normal(0, 0.05, (n_cls, a.sub_k, 256)).astype(np.float32)
                W_sub /= np.linalg.norm(W_sub, axis=2, keepdims=True)
                head.W.data.copy_(torch.from_numpy(W_sub.reshape(n_cls * a.sub_k, 256)))
            print(f"CosFace W (sub_k={a.sub_k}) from {'init model' if a.init else 'kgid'} class means ({time.time() - t0:.0f}s)", flush=True)
        log.append({"epoch": 0, "h1": rec0, "score": rec0["score"]})

    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))

    def save(ep, st):
        torch.save({"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "step": st, "best": best, "log": log},
                   out / "ckpt.tmp.pt")
        os.replace(out / "ckpt.tmp.pt", ck_p)

    lab_t = torch.from_numpy(lab).to(dev)
    t_ck = time.time()
    n_run = 0
    for ep in range(ep0, a.epochs):
        perm = epoch_perm(ep)
        batches = [perm[i * a.bs:(i + 1) * a.bs] for i in range(step0, steps_per_epoch)]
        gen = torch.Generator(device=dev)
        gen.manual_seed(a.seed * 1000 + ep * 7 + step0)
        t0, tl, ta, nl = time.time(), 0.0, 0.0, 0
        st = step0
        for bt in Loader(data, batches):
            rows, z, tu, tok, col, mask, pt, hd = to_dev(bt, dev, a.keep_min, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = model(z, tu, tok, col, mask, prev_tok=pt, hd=hd)
            y = lab_t[torch.from_numpy(rows).to(dev)]
            loss, acc = head(e.float(), y)
            if a.pair:
                l2, _ = head(F.normalize(e.float().view(-1, 2, e.shape[1]).mean(1), dim=-1), y[::2])
                loss = loss + a.pair_w * l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            st += 1
            n_run += 1
            if st % 50 == 0:
                tl, ta, nl = tl + loss.item(), ta + acc.item(), nl + 1
            if st % 500 == 0:
                print(f"  ep {ep + 1} step {st}/{steps_per_epoch} loss {tl / max(nl, 1):.3f} acc {ta / max(nl, 1):.3f} "
                      f"{(st - step0) / (time.time() - t0):.1f} it/s", flush=True)
            if stop[0] or (a.max_steps and n_run >= a.max_steps):
                save(ep, st)
                print(f"stopped at epoch {ep} step {st} (SIGTERM or --max_steps); rerun to continue", flush=True)
                return
            if time.time() - t_ck > a.ckpt_min * 60:
                save(ep, st)
                t_ck = time.time()
        step0 = 0
        Eall = np.zeros((len(moves), 256), np.float32)
        Eall[h1_rows] = embed_rows(model, data, h1_rows, dev)
        rec = {"epoch": ep + 1, "loss": round(tl / max(nl, 1), 4), "train_acc": round(ta / max(nl, 1), 4),
               "sec": round(time.time() - t0), "h1": h1_score(Eall, h1)}
        if a.cand_fold >= 0:
            rec["fold_score"], rec["asym"] = rec["h1"]["folds"][a.cand_fold], asym(Eall, h1, a.cand_fold)
        rec["score"] = rec["h1"]["score"]
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["score"] > best or a.save_last:
            best = rec["score"]
            torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep + 1}, out / "best.pt")
        save(ep + 1, 0)
        t_ck = time.time()
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print(f"best H1 {best:.4f} (baseline {log[0]['score']:.4f})", flush=True)


if __name__ == "__main__":
    main()
