"""Task 1 pairwise cross-encoder re-ranker over the kgid per-position dump (E-140; GPU box, Task 2 dir, next to seqagg.py).

    python xrank.py train --seq ../aicup-go-task1/task1v2_seq_fox.npz --h1 H1_folds.npz --dump runs/kgid1fox13k \
        --enc runs/seqagg_fox6k5/best.pt --enc_fox 6500 --out runs/xrank0
    python xrank.py score ... --out runs/xrank0 --diag ../aicup-go-t1eval/runs/diag     # V + w * X inside V's top k

Every system so far compares a question with a candidate through pooled vectors (position -> game -> player, then a
cosine); E-132 showed raw position MaxSim adds nothing. Here the comparison itself is learned: the question's position
tokens (frozen seqagg encoder output) cross-attend to the candidate's 10 games' position tokens, and the model outputs
one logit per (question, candidate):  logit = s * cos(seqagg question mean, seqagg candidate mean) + residual, with the
residual's last layer zero-initialised (step 0 = the seqagg cosine ranking).

Training players must be unseen by the encoder (otherwise the cosine is over-confident on them and the residual learns
on the wrong distribution -- the reason the HGB verifier trains on group 1). --enc is a seqagg trained with
--fox --fox_classes K; the re-ranker trains on the Fox classes after the first --enc_fox K (never seen by kgid either).
A training question: one class, n in {1,2,3,5} query games + 10 other games as its candidate entry, plus --n_neg other
classes (10 games each; --n_hard of them from the class's 50 nearest classes by seqagg class mean). Listwise CE.

H1 (never trained on) is scored every --eval_every steps: re-rank the seqagg cosine top k of each question.
Resumable (gq spec 6.5): ckpt.pt every --ckpt_min minutes; SIGTERM saves and exits; the same command continues.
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

from seqagg import FOX_GROUP, RANK_W, Data, Loader, SeqAgg, to_dev

SIZES = (1, 2, 3, 5)
NC = 10  # games per candidate


def encode(enc: SeqAgg, z, turn, col, mask):
    """SeqAgg.forward (no_tok), also returning the per-position hidden states. -> h [B,K,d], emb [B,256]."""
    m = mask.float()[..., None]
    base = F.normalize((z * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)
    h = enc.inp(z) + enc.turn(turn) + enc.col(col)[:, None]
    h = enc.norm(enc.enc(h, src_key_padding_mask=~mask))
    a = enc.att(h).squeeze(-1).float().masked_fill(~mask, -1e4)
    w = torch.softmax(a, 1)[..., None]
    mu = (w * h).sum(1)
    sd = ((w * h * h).sum(1) - mu * mu).clamp(min=1e-5).sqrt()
    return h, F.normalize(enc.alpha * base + enc.head(torch.cat([mu, sd], 1)).float(), dim=-1)


class XRank(nn.Module):
    def __init__(self, d=256, layers=2, heads=8, ff=1024, drop=0.1, s=30.0):
        super().__init__()
        self.side = nn.Embedding(2, d)  # 0 = question token, 1 = candidate token
        self.inq, self.inc = nn.LayerNorm(d), nn.LayerNorm(d)
        layer = nn.TransformerDecoderLayer(d, heads, ff, drop, activation="gelu", batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))
        self.head = nn.Sequential(nn.Linear(2 * d + 1, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.s = nn.Parameter(torch.tensor(float(s)))

    def forward(self, hq, mq, hc, mc, cos):
        """hq [P,Lq,d] question tokens, mq [P,Lq] (True = keep); hc [P,Lc,d], mc [P,Lc]; cos [P]. -> logit [P], residual."""
        q = self.inq(hq) + self.side.weight[0]
        c = self.inc(hc) + self.side.weight[1]
        x = self.norm(self.dec(q, c, tgt_key_padding_mask=~mq, memory_key_padding_mask=~mc))
        a = self.att(x).squeeze(-1).float().masked_fill(~mq, -1e4)
        w = torch.softmax(a, 1)[..., None]
        mu = (w * x).sum(1)
        mx = x.masked_fill(~mq[..., None], -1e4).amax(1)
        r = self.head(torch.cat([mu, mx, cos[:, None].to(mu.dtype)], 1)).squeeze(-1).float()
        return self.s * cos + r, r


def gather_tokens(h, mask, idx):
    """h [G,K,d], mask [G,K]; idx [P,n] long indices into G (-1 = pad). -> [P,n*K,d], [P,n*K]."""
    P, n = idx.shape
    ok = idx >= 0
    j = idx.clamp(min=0)
    return h[j].reshape(P, n * h.shape[1], -1), (mask[j] & ok[..., None]).reshape(P, -1)


def pair_logits(model, h, emb, mask, q_idx, c_idx, chunk=256):
    """q_idx [P,5] / c_idx [P,10]: game indices into h for each (question, candidate) pair."""
    def mean_emb(idx):
        ok = (idx >= 0).float()[..., None]
        return F.normalize((emb[idx.clamp(min=0)] * ok).sum(1), dim=-1)
    cos = (mean_emb(q_idx) * mean_emb(c_idx)).sum(-1)
    out, res = [], []
    for i in range(0, len(q_idx), chunk):
        hq, mq = gather_tokens(h, mask, q_idx[i:i + chunk])
        hc, mc = gather_tokens(h, mask, c_idx[i:i + chunk])
        # question tokens are packed game by game (pad games last): trim the trailing all-pad games
        lq = int((q_idx[i:i + chunk] >= 0).sum(1).max()) * h.shape[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, r = model(hq[:, :lq], mq[:, :lq], hc, mc, cos[i:i + chunk])
        out.append(lo)
        res.append(r)
    return torch.cat(out), torch.cat(res), cos


def sub_mask(mask, k, gen):
    """Keep a random k of each game's valid positions (all if it has fewer)."""
    if not k:
        return mask
    r = torch.rand(mask.shape, device=mask.device, generator=gen).masked_fill(~mask, 2.0)
    return mask & (r.argsort(1).argsort(1) < k)


@torch.no_grad()
def encode_rows(enc, data, rows, dev, bs=1024):
    """-> h [N,K,d] float16 (GPU), emb [N,256] float32 (GPU), mask [N,K], in the order of `rows`."""
    order = np.argsort(rows)
    srt = rows[order]
    H = E = M = None
    pos = 0
    for b in Loader(data, [srt[i:i + bs] for i in range(0, len(srt), bs)]):
        _, z, tu, _, col, mask = to_dev(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, e = encode(enc, z, tu, col, mask)
        if H is None:
            H = torch.zeros((len(rows),) + h.shape[1:], dtype=torch.float16, device=dev)
            E = torch.zeros((len(rows), e.shape[1]), device=dev)
            M = torch.zeros((len(rows), mask.shape[1]), dtype=torch.bool, device=dev)
        ix = torch.from_numpy(order[pos:pos + len(z)]).to(dev)
        H[ix], E[ix], M[ix] = h.to(torch.float16), e.float(), mask
        pos += len(z)
    return H, E, M


def rank_score(S, truth_pos):
    """S [nq,k] scores of the k listed candidates; truth_pos [nq] index of the truth in the list (-1 = absent)."""
    top = np.argsort(-S, 1)[:, :5]
    return ((top == truth_pos[:, None]) * RANK_W).sum(1)


def zs(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)


@torch.no_grad()
def fold_scores(model, enc, data, dev, cand_rows, cand_owner, query_rows, query_owner, top):
    """Re-rank lists: top [nq,k] candidate ids per question. -> logit, residual, cos, each [nq,k] (numpy)."""
    model.eval()
    rows = np.concatenate([cand_rows, query_rows])
    H, E, M = encode_rows(enc, data, rows, dev)
    nc, nq, k = cand_owner.max() + 1, len(top), top.shape[1]
    cg = np.full((nc, NC), -1, np.int64)
    for c in range(nc):
        g = np.flatnonzero(cand_owner == c)[:NC]
        cg[c, :len(g)] = g
    qg = np.full((nq, 5), -1, np.int64)
    for q in range(nq):
        g = np.flatnonzero(query_owner == q)[:5] + len(cand_rows)
        qg[q, :len(g)] = g
    order = np.argsort((qg >= 0).sum(1), kind="stable")  # by question size: less padding per chunk
    q_idx = torch.from_numpy(np.repeat(qg[order], k, 0)).to(dev)
    c_idx = torch.from_numpy(cg[top[order].ravel()]).to(dev)
    lo, r, cos = pair_logits(model, H, E, M, q_idx, c_idx, chunk=200)
    inv = np.argsort(order)
    out = [x.float().cpu().numpy().reshape(nq, k)[inv] for x in (lo, r, cos)]
    model.train()
    return out


def h1_eval(model, enc, data, dev, h1, k):
    """Embedding-only: seqagg (centred, as seqagg.h1_score) top k of each question, re-ranked by the model."""
    rec = {"base": [], "logit": [], "base+res": [], "in_top": []}
    per_n = {n: {"base": [], "logit": []} for n in SIZES}
    for i in range(4):
        cr, co = h1[f"fold{i}_cand"], h1[f"fold{i}_cand_owner"]
        qr, qo = h1[f"fold{i}_query"], h1[f"fold{i}_query_owner"]
        truth, sizes = h1[f"fold{i}_truth"], h1[f"fold{i}_sizes"]
        _, Eg, _ = encode_rows(enc, data, np.concatenate([cr, qr]), dev)
        Eg = Eg.double().cpu().numpy()
        Xc, Xq = Eg[:len(cr)], Eg[len(cr):]
        mu = Xc.mean(0)
        C = np.zeros((co.max() + 1, Xc.shape[1]))
        np.add.at(C, co, Xc - mu)
        Q = np.zeros((qo.max() + 1, Xc.shape[1]))
        np.add.at(Q, qo, Xq - mu)
        S = (Q / np.linalg.norm(Q, axis=1, keepdims=True)) @ (C / np.linalg.norm(C, axis=1, keepdims=True)).T
        top = np.argsort(-S, 1)[:, :k]
        tpos = np.array([np.flatnonzero(top[q] == truth[q])[0] if (top[q] == truth[q]).any() else -1
                         for q in range(len(truth))])
        lo, r, _ = fold_scores(model, enc, data, dev, cr, co, qr, qo, top)
        Sk = np.take_along_axis(S, top, 1)
        s_base, s_lo = rank_score(Sk, tpos), rank_score(lo, tpos)
        rec["base"].append(s_base.mean())
        rec["logit"].append(s_lo.mean())
        rec["base+res"].append(rank_score(Sk * float(model.s.detach()) + r, tpos).mean())
        rec["in_top"].append((tpos >= 0).mean())
        for n in SIZES:
            per_n[n]["base"].append(s_base[sizes == n].mean())
            per_n[n]["logit"].append(s_lo[sizes == n].mean())
    out = {k_: round(float(np.mean(v)), 4) for k_, v in rec.items()}
    out["folds"] = [round(float(v), 4) for v in rec["logit"]]
    out["per_n"] = {str(n): [round(float(np.mean(per_n[n][m])), 4) for m in ("base", "logit")] for n in SIZES}
    out["s"] = round(float(model.s), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "score"])
    ap.add_argument("--seq", required=True)
    ap.add_argument("--h1", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--enc", required=True, help="seqagg best.pt (--no_tok, --fox --fox_classes K)")
    ap.add_argument("--enc_fox", type=int, required=True, help="K: Fox classes the encoder was trained on (skipped)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bq", type=int, default=8, help="questions per step")
    ap.add_argument("--n_neg", type=int, default=15)
    ap.add_argument("--n_hard", type=int, default=10)
    ap.add_argument("--near", type=int, default=50, help="hard negatives come from this many nearest classes")
    ap.add_argument("--keep", type=int, default=48, help="train: positions kept per game (0 = all valid)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--ckpt_min", type=float, default=8.0)
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test: stop this run after this many steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--comp_frac", type=float, default=0.0,
                    help="share of training questions from group 1 (competition players the encoder never saw)")
    ap.add_argument("--enc_lr", type=float, default=0.0, help="> 0: fine-tune the seqagg encoder too (true cross-encoder)")
    ap.add_argument("--diag", default="", help="score: dir with S_fold{i}.npz from task1.diag (V and the fold rows)")
    ap.add_argument("--w", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0, 2.0])
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(a.seq)
    group, own = d["group"], d["own"]
    h1 = dict(np.load(a.h1))
    data = Data(Path(a.dump), d["moves"], own)
    assert len(data.NV) == len(group)

    eck = torch.load(a.enc, map_location=dev, weights_only=False)
    ea = eck["args"]
    # seqagg_fox6k5 was trained on task1v2_seq_fox6k5.npz = the first 1,627,779 rows of task1v2_seq_fox.npz (checked:
    # same group / label / player), i.e. Fox labels 3384..9883 -> --enc_fox 6500. The caller is trusted on K.
    assert ea["no_tok"] and ea["fox"], "encoder must be a --no_tok --fox seqagg"
    enc = SeqAgg(d=ea["d"], layers=ea["layers"], drop=ea["drop"], alpha=ea["alpha"], use_tok=False).to(dev)
    enc.load_state_dict(eck["model"])
    enc.eval().requires_grad_(False)
    model = XRank(d=ea["d"], layers=a.layers, drop=a.drop).to(dev)

    if a.cmd == "score":
        ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        if "enc" in ck:
            enc.load_state_dict(ck["enc"])
        print(f"xrank step {ck['step']}; H1 (seqagg top {a.k}): {json.dumps(h1_eval(model, enc, data, dev, h1, a.k))}", flush=True)
        res = {w: [] for w in [0.0, None] + a.w}
        res_r = {w: [] for w in a.w}
        sz_all = []
        for fi in range(4):
            z = np.load(Path(a.diag) / f"S_fold{fi}.npz")
            SV, truth = z["V"], z["truth"]
            top = np.argsort(-SV, 1)[:, :a.k]
            tpos = np.array([np.flatnonzero(top[q] == truth[q])[0] if (top[q] == truth[q]).any() else -1
                             for q in range(len(truth))])
            lo, r, _ = fold_scores(model, enc, data, dev, z["cand_erow"], z["cand_owner"], z["query_erow"],
                                   z["query_owner"], top)
            Vz = zs(np.take_along_axis(SV, top, 1))
            for w in res:
                res[w].append(rank_score(zs(lo) if w is None else Vz + w * zs(lo), tpos))
            for w in res_r:
                res_r[w].append(rank_score(Vz + w * zs(r), tpos))
            sz_all.append(z["sizes"])
            np.savez_compressed(out / f"X_fold{fi}.npz", top=top, logit=lo, res=r)
            print(f"fold {fi}: truth in V top {a.k}: {(tpos >= 0).mean():.3f}", flush=True)
        sz = np.concatenate(sz_all)
        b0 = np.concatenate(res[0.0])

        def line(lab, lst):
            s = np.concatenate(lst)
            dd = s - b0
            print(f"  {lab:14s} {s.mean():.4f} ({dd.mean():+.4f} +- {dd.std() / np.sqrt(len(dd)):.4f})  "
                  + "  ".join(f"@{n} {s[sz == n].mean():.4f}" for n in SIZES)
                  + "  folds " + " ".join(f"{(x - y).mean():+.4f}" for x, y in zip(lst, res[0.0])), flush=True)
        for w, lst in res.items():
            line("V" if w == 0.0 else "X alone" if w is None else f"V + {w} X", lst)
        for w, lst in res_r.items():
            line(f"V + {w} res", lst)
        return

    # ---- training classes: Fox classes the encoder never saw
    fr = np.flatnonzero(group == FOX_GROUP)
    fl = d["label"][fr].astype(np.int64)
    keep = fl >= fl.min() + a.enc_fox
    fr, fl = fr[keep], fl[keep]
    _, y = np.unique(fl, return_inverse=True)
    n_fox = int(y.max()) + 1
    if a.comp_frac:  # group 1: 1,200 competition players (>= 15 games each), unseen by the encoder, disjoint from H1
        cr = np.flatnonzero(group == 1)
        _, yc = np.unique(d["player"][cr], return_inverse=True)
        fr, y = np.concatenate([fr, cr]), np.concatenate([y, yc + n_fox])
    n_cls = int(y.max()) + 1
    dom = (np.arange(n_cls) >= n_fox).astype(np.int64)
    dom_cls = [np.flatnonzero(dom == k) for k in (0, 1)]
    order = np.argsort(y, kind="stable")
    fr, y = fr[order], y[order]
    cnt = np.bincount(y)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    assert cnt.min() >= NC + 5
    print(f"train: {n_fox} unseen Fox classes + {n_cls - n_fox} group-1 players, {len(fr)} games; xrank params "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)

    near_p = out / "near.npy"
    if near_p.exists():
        near = np.load(near_p)
    else:  # nearest classes by seqagg class mean (hard negatives)
        t0 = time.time()
        W = torch.zeros(n_cls, 256, device=dev)
        yt = torch.from_numpy(y).to(dev)
        bs = 4096
        with torch.no_grad():
            for i in range(0, len(fr), bs * 16):  # fr is sorted by class, rows inside a class are contiguous-ish
                rows = fr[i:i + bs * 16]
                _, E, _ = encode_rows(enc, data, rows, dev, bs=bs)
                W.index_add_(0, yt[i:i + bs * 16], E)
                del E
        W = F.normalize(W, dim=-1)
        sim = W @ W.T
        sim.fill_diagonal_(-2)
        dt = torch.from_numpy(dom).to(dev)
        sim[dt[:, None] != dt[None]] = -2  # negatives come from the question's own domain
        near = sim.topk(a.near, 1).indices.cpu().numpy()
        np.save(near_p, near)
        print(f"class neighbours done ({time.time() - t0:.0f}s)", flush=True)

    def make_question(rng):
        """-> rows [5 + (1 + n_neg) * 10] (query padded with -1), the positive candidate is entry 0."""
        pool = dom_cls[int(a.comp_frac > 0 and rng.random() < a.comp_frac)]
        c = int(pool[rng.integers(len(pool))])
        n = SIZES[int(rng.integers(len(SIZES)))]
        g = fr[start[c] + rng.permutation(cnt[c])[:n + NC]]
        hard = rng.choice(near[c], a.n_hard, replace=False)
        rand = rng.choice(pool, a.n_neg - a.n_hard + 16, replace=False)
        rand = rand[~np.isin(rand, np.append(hard, c))][:a.n_neg - a.n_hard]
        negs = [fr[start[k] + rng.permutation(cnt[k])[:NC]] for k in np.concatenate([hard, rand])]
        q = np.full(5, -1, np.int64)
        q[:n] = g[:n]
        return np.concatenate([q, g[n:]] + negs)

    def make_batch(step):
        rng = np.random.default_rng(a.seed * 1_000_003 + step)
        return np.stack([make_question(rng) for _ in range(a.bq)])  # [bq, 5 + 16 * 10]

    class StepData:  # Loader-compatible: get(step) reads the step's games
        def get(self, step):
            Bm = make_batch(step)
            flat = Bm.ravel()
            rows = flat[flat >= 0]
            return Bm, data.get(rows)

    params = list(model.parameters())
    groups = [{"params": params, "lr": a.lr}]
    if a.enc_lr:
        enc.requires_grad_(True)
        groups.append({"params": list(enc.parameters()), "lr": a.enc_lr})
        params = params + groups[1]["params"]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    warm = min(500, a.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    ck_p = out / "ckpt.pt"
    step0, log = 0, []
    if ck_p.exists():
        ck = torch.load(ck_p, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        if "enc" in ck:
            enc.load_state_dict(ck["enc"])
        step0, log = ck["step"], ck["log"]
        print(f"resumed at step {step0}", flush=True)
    else:
        rec = {"step": 0, "h1": h1_eval(model, enc, data, dev, h1, a.k)}
        log.append(rec)
        print(json.dumps(rec), flush=True)

    def enc_sd():
        return {"enc": enc.state_dict()} if a.enc_lr else {}

    def save(st):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": st,
                    "log": log, **enc_sd()}, out / "ckpt.tmp.pt")
        os.replace(out / "ckpt.tmp.pt", ck_p)

    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    n_cand = 1 + a.n_neg
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed * 1000 + step0)
    t0, t_ck, tl, ta, tb, nl, n_run = time.time(), time.time(), 0.0, 0.0, 0.0, 0, 0
    st = step0
    target = torch.zeros(a.bq, dtype=torch.long, device=dev)
    for Bm, batch in Loader(StepData(), range(step0, a.steps), n_threads=6, depth=8):
        _, z, tu, _, col, mask = to_dev(batch, dev)
        enc.train(bool(a.enc_lr))
        with torch.set_grad_enabled(bool(a.enc_lr)), torch.autocast("cuda", dtype=torch.bfloat16):
            h, emb = encode(enc, z, tu, col, mask)  # the cosine uses all valid positions, as at test time
        mask = sub_mask(mask, a.keep, gen)
        flat = Bm.ravel()
        gi = np.full(len(flat), -1, np.int64)
        gi[flat >= 0] = np.arange((flat >= 0).sum())
        gi = torch.from_numpy(gi.reshape(Bm.shape)).to(dev)
        q_idx = gi[:, :5].repeat_interleave(n_cand, 0)                 # [bq * n_cand, 5]
        c_idx = gi[:, 5:].reshape(a.bq * n_cand, NC)                   # [bq * n_cand, 10]
        lo, _, cos = pair_logits(model, h.float(), emb, mask, q_idx, c_idx, chunk=10 ** 6)
        lo = lo.view(a.bq, n_cand)
        loss = F.cross_entropy(lo, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        st += 1
        n_run += 1
        if st % 20 == 0:
            tl, nl = tl + loss.item(), nl + 1
            ta += (lo.argmax(1) == 0).float().mean().item()
            tb += (cos.view(a.bq, n_cand).argmax(1) == 0).float().mean().item()
        if st % 500 == 0:
            print(f"  step {st}/{a.steps} loss {tl / max(nl, 1):.3f} acc {ta / max(nl, 1):.3f} (cos alone "
                  f"{tb / max(nl, 1):.3f}) s {float(model.s):.1f} {(st - step0) / (time.time() - t0):.2f} it/s", flush=True)
        if st % a.eval_every == 0 or st == a.steps:
            enc.eval()
            rec = {"step": st, "loss": round(tl / max(nl, 1), 4), "acc": round(ta / max(nl, 1), 4),
                   "cos_acc": round(tb / max(nl, 1), 4), "h1": h1_eval(model, enc, data, dev, h1, a.k)}
            tl = ta = tb = 0.0
            nl = 0
            log.append(rec)
            print(json.dumps(rec), flush=True)
            torch.save({"model": model.state_dict(), "args": vars(a), "step": st, **enc_sd()}, out / "best.pt")  # last, no picking
            save(st)
            t_ck = time.time()
        if stop[0] or (a.max_steps and n_run >= a.max_steps):
            save(st)
            print(f"stopped at step {st} (SIGTERM or --max_steps); rerun to continue", flush=True)
            return
        if time.time() - t_ck > a.ckpt_min * 60:
            save(st)
            t_ck = time.time()
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print(f"done: H1 {log[-1]['h1']}", flush=True)


if __name__ == "__main__":
    main()
