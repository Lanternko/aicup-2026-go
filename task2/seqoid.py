"""Task 2 sequence-aggregated opponent identification (P1 + P2: kgid1 dump -> SeqAgg -> embeddings).

    python seqoid.py dump  --data task2_seq.npz --init runs/kgid1/best.pt --side own --out runs/t2dump_own
    python seqoid.py dump  --data task2_seq.npz --init runs/kgid1/best.pt --side opp --out runs/t2dump_opp
    python seqoid.py train --data task2_seq.npz --players task2_player.npy --dump runs/t2dump_own \
        --no_val --init runs/seqagg_fox13k/best.pt --out runs/seqoid_g_ft
    python seqoid.py embed --data task2_seq.npz --players task2_player.npy \
        --dump_own runs/t2dump_own --dump_opp runs/t2dump_opp --no_val --out runs/seqoid_g_ft

Why: oppid.py uses plain mean pooling over 48 random positions (closed-set top-1 ~21%). In Task 1,
replacing kgid1 mean pooling with SeqAgg (4-layer Transformer + attentive statistics pooling over
96 positions) lifted H1 from 0.668 to 0.730 (+0.062), and Fox-13k pretraining reached 0.753.
Because kgid1 was trained purely on Task 1 games (0 overlap with Task 2), dumping Task 2 positions
with kgid1 has zero leakage on all 7,903 Task 2 players.

Resumable (gq spec 6.5): dump checkpoints every 2000-game chunk; train checkpoints every --ckpt_min
minutes and at epoch end; SIGTERM finishes current unit, saves atomically, and exits cleanly.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import kgft as KG
    from kgid import KGId, dump_turns
    from seqagg import CosFace, Data, Loader, SeqAgg
except ImportError:
    from task1.kgid import KGId, dump_turns
    from task1.seqagg import CosFace, Data, Loader, SeqAgg
    from task2 import kgft as KG

DUMP_CHUNK = 2000
MAX_TURN, N_TOK = 256, 363


class SubCenterCosFace(nn.Module):
    def __init__(self, d, n_cls, k=3, s=30.0, m=0.30):
        super().__init__()
        self.n_cls, self.k, self.s, self.m = n_cls, k, s, m
        self.W = nn.Parameter(torch.empty(n_cls * k, d))
        nn.init.xavier_uniform_(self.W)

    def forward(self, e, y):
        cos = F.linear(e, F.normalize(self.W, dim=-1)).view(-1, self.n_cls, self.k).max(dim=-1).values
        logits = cos.clone()
        logits[torch.arange(len(y), device=y.device), y] -= self.m
        loss = F.cross_entropy(logits * self.s, y)
        return loss, (cos.argmax(1) == y).float().mean()


def to_dev_t2(batch, dev, keep_min=0, gen=None):
    rows, z, tu, tok, col, nv = batch[:6]
    pt = batch[6] if len(batch) > 6 else None
    hd = batch[7] if len(batch) > 7 else None
    z = torch.from_numpy(z).to(dev, non_blocking=True)
    tu, tok = torch.from_numpy(tu).to(dev), torch.from_numpy(tok).to(dev)
    col, nv = torch.from_numpy(col).to(dev), torch.from_numpy(nv).to(dev)
    pt = torch.from_numpy(pt).to(dev).clamp(max=N_TOK - 1) if pt is not None else None
    hd = torch.from_numpy(hd).to(dev) if hd is not None else None
    K = z.shape[1]
    nv = nv.clamp(min=1)
    mask = torch.arange(K, device=dev)[None] < nv[:, None]
    if keep_min:
        lo = torch.minimum(nv, torch.full_like(nv, keep_min))
        k = lo + (torch.rand(len(nv), device=dev, generator=gen) * (nv - lo + 1)).long().clamp(max=nv - lo)
        r = torch.rand(len(nv), K, device=dev, generator=gen).masked_fill(~mask, 2.0)
        mask = r.argsort(1).argsort(1) < k[:, None]
    return rows, z.float(), tu.clamp(max=MAX_TURN - 1), tok.clamp(max=N_TOK - 1), col, mask, pt, hd


def make_gallery(group, player, no_val, min_games=4, ho_min=6):
    """Exact same gallery & held-out split as task2/oppid.py (deterministic seed 20261119)."""
    gal = (group == 0) if no_val else (group < 2)
    cnt = np.bincount(player[gal], minlength=int(player.max()) + 1)
    cls_players = np.flatnonzero(cnt >= min_games)
    cls_of = np.full(len(cnt) + 1, -1, np.int64)
    cls_of[cls_players] = np.arange(len(cls_players))
    lab = np.where(gal, cls_of[player], -1)
    rows = np.flatnonzero(lab >= 0)
    order = rows[np.argsort(lab[rows], kind="stable")]
    ls = lab[order]
    starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
    cnts = np.diff(np.r_[starts, len(order)])
    off = (np.random.default_rng(20261119).random(len(starts)) * cnts).astype(np.int64)
    ho = np.sort(order[starts + off][cnts >= ho_min])
    train_rows = np.setdiff1d(rows, ho)
    return cls_players, cls_of, lab, train_rows, ho


def cmd_dump(a):
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(a.data)
    moves, group = d["moves"], d["group"]
    black = d["black"].astype(bool)
    side_black = black if a.side == "own" else ~black
    uval = np.unique(d["val_rows"])
    mrows = KG.meta_rows(a.kgpy, dev)

    model = KGId(KG.load_kg(a.ckpt, a.kgpy, "cpu"), freeze=12).to(dev).to(memory_format=torch.channels_last)
    sd = torch.load(a.init, map_location=dev, weights_only=False)
    missing, unexpected = model.load_state_dict(
        {k.removeprefix("_orig_mod."): v for k, v in sd["model"].items()}, strict=False)
    assert not missing, f"missing keys in --init: {missing}"
    if unexpected:
        print(f"ignored {len(unexpected)} aux keys in --init (e.g. {unexpected[:3]})", flush=True)
    model.eval()
    fwd = model if a.no_compile else torch.compile(model)

    @torch.no_grad()
    def positions(built):
        arrs = [torch.from_numpy(np.ascontiguousarray(x.reshape(-1, *x.shape[2:]))).to(dev) for x in built]
        board, mv, prev, ko, tn = arrs
        zs = []
        for i in range(0, len(mv), a.ebs):
            s = slice(i, i + a.ebs)
            n = len(mv[s])
            sp, gl, me = KG.kg_inputs(board[s], prev[s], ko[s], tn[s], mrows)
            m = mv[s]
            if n < a.ebs:
                p = a.ebs - n
                sp, gl, me = (torch.cat([t, t[:1].expand(p, *t.shape[1:])]) for t in (sp, gl, me))
                m = torch.cat([m, m[:1].expand(p)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zs.append(fwd(sp.contiguous(memory_format=torch.channels_last), gl, me, m)[:n].float())
        return torch.cat(zs)

    K, N = a.embed_k, len(moves)
    n_ch = math.ceil(N / DUMP_CHUNK)

    def mm(name, shape, dt):
        p = out / name
        return np.lib.format.open_memmap(p, mode="r+" if p.exists() else "w+", dtype=dt, shape=shape)

    Z = mm("dump_z.npy", (N, K, 256), np.float16)
    TU = mm("dump_turns.npy", (N, K), np.int16)
    NV = mm("dump_nv.npy", (N,), np.int16)
    done_p = out / "dump_done.npy"
    done = np.load(done_p) if done_p.exists() else np.zeros(n_ch, bool)
    assert len(done) == n_ch and Z.shape == (N, K, 256)

    if a.side == "opp":
        # Only need chunks that contain train (group==0), valq (uval), or test (group>=2)
        need = (group == 0) | (group >= 2)
        need[uval] = True
        need_ch = np.unique(np.flatnonzero(need) // DUMP_CHUNK)
        # Prioritize valq + test chunks first
        prio = np.unique(np.concatenate([uval, np.flatnonzero(group >= 2)]) // DUMP_CHUNK)
        order = np.concatenate([prio, np.setdiff1d(need_ch, prio)])
        # Mark unneeded chunks as already done
        unneeded = np.setdiff1d(np.arange(n_ch), need_ch)
        if len(unneeded):
            done[unneeded] = True
    else:
        order = np.arange(n_ch)

    todo = [int(c) for c in order if not done[c]]
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    print(f"dump side={a.side} K={K}: {N} rows, {len(todo)}/{n_ch} chunks left; init step {sd.get('step', '?')}",
          flush=True)

    def build(c):
        r = np.arange(c * DUMP_CHUNK, min(N, (c + 1) * DUMP_CHUNK))
        T, nv = dump_turns(moves, side_black, r, K, a.embed_seed + int(c))
        return r, T, nv, KG.kg_build_keeps(moves[r], T)

    t0, n_run = time.time(), 0
    nxt, th = [None], None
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
                  f"ETA {(len(todo) - k - 1) * el / n_run / 3600:.2f} h", flush=True)
        if th:
            th.join()
            th = None
        if stop[0] or (a.max_steps and n_run >= a.max_steps):
            print(f"stopped after {n_run} chunks (SIGTERM or --max_steps)", flush=True)
            return

    if done.all():
        (out / "dump_meta.json").write_text(json.dumps({
            "side": a.side, "K": K, "seed": a.embed_seed, "rows": N, "chunk": DUMP_CHUNK,
        }))
        print(f"dump complete ({a.side})", flush=True)


def init_cosface_w(model, data: Data, rows, lab, n_cls, dev, base_only=True):
    """Class means in the initial embedding space (kgid mean if base_only, else pretrained SeqAgg)."""
    W = np.zeros((n_cls, 256), np.float64)
    e = embed_rows_t2(model, data, rows, dev, bs=1024, base_only=base_only)
    np.add.at(W, lab[rows], e.astype(np.float64))
    W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-8
    return W.astype(np.float32)


def make_seqagg(d=256, layers=4, ff=1024, drop=0.1, alpha=1.0, use_tok=True, att_heads=1, use_geo=False):
    kw = dict(zdim=256, d=d, layers=layers, ff=ff, drop=drop, alpha=alpha, use_tok=use_tok)
    if att_heads != 1 or use_geo:
        kw["att_heads"] = att_heads
        kw["use_geo"] = use_geo
    return SeqAgg(**kw)


def make_data(dump: Path, moves, own, hd=None):
    try:
        return Data(dump, moves, own, hd=hd)
    except TypeError:
        return Data(dump, moves, own)


@torch.no_grad()
def embed_rows_t2(model, data, rows, dev, bs=1024, base_only=False):
    model.eval()
    out = np.zeros((len(rows), 256), np.float32)
    order = np.argsort(rows)
    srt = rows[order]
    batches = [srt[i:i + bs] for i in range(0, len(srt), bs)]
    pos = 0
    use_geo = getattr(model, "use_geo", False)
    for b in Loader(data, batches):
        _, z, tu, tok, col, mask, pt, hd = to_dev_t2(b, dev)
        if base_only:
            m = mask.float()[..., None]
            e = F.normalize((z * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = model(z, tu, tok, col, mask, pt, hd) if use_geo else model(z, tu, tok, col, mask)
        out[order[pos:pos + len(z)]] = e.float().cpu().numpy()
        pos += len(z)
    model.train()
    return out


def cmd_train(a):
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train_done.json").exists():
        print(f"{out}/train_done.json exists; nothing to do", flush=True)
        return

    d = np.load(a.data)
    moves, group = d["moves"], d["group"]
    hd_all = d["hd"] if "hd" in d.files else None
    own_col = (1 - d["black"].astype(np.int64))  # 0=black, 1=white (same convention as task1 seqagg)
    player = np.load(a.players)
    cls_players, cls_of, lab, train_rows, ho = make_gallery(group, player, a.no_val, a.min_games, a.ho_min)
    n_cls = len(cls_players)
    data = make_data(Path(a.dump), moves, own_col, hd=hd_all)

    ff = a.ff or (4 * a.d)
    if a.init and not a.ff:
        sd0_peek = torch.load(a.init, map_location="cpu", weights_only=False)
        for k, v in sd0_peek["model"].items():
            if k.endswith("enc.layers.0.linear1.weight"):
                ff = int(v.shape[0])
                break
        del sd0_peek
    a.ff = ff
    model = make_seqagg(d=a.d, layers=a.layers, ff=ff, drop=a.drop, alpha=a.alpha,
                        use_tok=not a.no_tok, att_heads=a.att_heads, use_geo=a.geo).to(dev)
    head = (SubCenterCosFace(256, n_cls, k=a.sub_k, m=a.margin) if a.sub_k > 1
            else CosFace(256, n_cls, m=a.margin)).to(dev)

    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": a.lr, "weight_decay": a.wd},
        {"params": head.parameters(), "lr": a.w_lr, "weight_decay": 0.0},
    ])
    spe = len(train_rows) // a.bs
    total = max(1, a.max_steps or spe * a.epochs)
    warm = max(1, min(1000, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    cp = out / "ckpt.pt"
    ep0, b0, step, best_ho, log = 0, 0, 0, -1.0, []
    if cp.exists():
        sd = torch.load(cp, map_location=dev, weights_only=False)
        model.load_state_dict(sd["model"]), head.load_state_dict(sd["head"])
        opt.load_state_dict(sd["opt"]), sched.load_state_dict(sd["sched"])
        ep0, b0, step, best_ho, log = sd["ep"], sd["b"], sd["step"], sd["best_ho"], sd["log"]
        print(f"resumed from {cp}: ep {ep0} batch {b0} step {step} best_ho {best_ho:.4f}", flush=True)
    else:
        if a.init:
            sd0 = torch.load(a.init, map_location=dev, weights_only=False)
            msd = {k.removeprefix("_orig_mod."): v for k, v in sd0["model"].items()}
            # Drop tok embedding if shapes/flags differ
            if a.no_tok:
                msd = {k: v for k, v in msd.items() if not k.startswith("tok.")}
            missing, unexpected = model.load_state_dict(msd, strict=False)
            print(f"init SeqAgg from {a.init}: missing={missing} unexpected={unexpected}", flush=True)
        W0 = init_cosface_w(model, data, train_rows, lab, n_cls, dev, base_only=not bool(a.init))
        if a.sub_k > 1:
            rng_w = np.random.default_rng(a.seed + 999)
            W0k = np.repeat(W0[:, None, :], a.sub_k, axis=1) + 0.02 * rng_w.standard_normal((n_cls, a.sub_k, 256)).astype(np.float32)
            W0k /= np.linalg.norm(W0k, axis=-1, keepdims=True) + 1e-8
            head.W.data.copy_(torch.from_numpy(W0k.reshape(n_cls * a.sub_k, 256)).to(dev))
        else:
            head.W.data.copy_(torch.from_numpy(W0).to(dev))

    @torch.no_grad()
    def eval_ho(base_only=False):
        t = time.time()
        e = embed_rows_t2(model, data, ho, dev, base_only=base_only)
        W = F.normalize(head.W.float(), dim=-1).cpu().numpy()
        if a.sub_k > 1:
            cos = (e @ W.T).reshape(len(e), n_cls, a.sub_k).max(axis=-1)
        else:
            cos = e @ W.T
        y = lab[ho]
        top5 = np.argpartition(-cos, 5, axis=1)[:, :5]
        top1 = cos.argmax(1)
        hit = top1 == y
        c1 = cos[np.arange(len(ho)), top1]
        return {
            "ho_top1": round(float(hit.mean()), 4),
            "ho_top5": round(float((top5 == y[:, None]).any(1).mean()), 4),
            "ho_cos_med": round(float(np.median(c1[hit])) if hit.any() else 0.0, 4),
            "eval_sec": round(time.time() - t, 1),
        }

    if step == 0:
        print(f"train {len(train_rows)} classes {n_cls} ho {len(ho)} no_val={a.no_val} spe={spe}", flush=True)
        print(f"step 0 base (kgid mean): {eval_ho(base_only=True)}", flush=True)
        if a.init:
            ev0 = eval_ho(base_only=False)
            print(f"step 0 init (pretrained SeqAgg): {ev0}", flush=True)
            if a.epochs == 0:
                torch.save({
                    "model": model.state_dict(), "head": head.state_dict(),
                    "step": 0, "epoch": 0, "ho_top1": ev0["ho_top1"],
                    "cls_players": cls_players, "no_val": a.no_val, "args": vars(a),
                }, out / "best.pt")
                (out / "train_done.json").write_text(json.dumps({"best_ho": ev0["ho_top1"], "log": [ev0]}, indent=1))
                print(f"zero-shot saved best.pt: ho_top1={ev0['ho_top1']:.4f}", flush=True)
                return

    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    gen = torch.Generator(device=dev).manual_seed(a.seed + 777)
    t_ckpt = time.time()

    def save_ckpt(ep, b):
        torch.save({
            "model": model.state_dict(), "head": head.state_dict(),
            "opt": opt.state_dict(), "sched": sched.state_dict(),
            "ep": ep, "b": b, "step": step, "best_ho": best_ho, "log": log,
            "cls_players": cls_players, "no_val": a.no_val,
        }, out / "ckpt.tmp")
        os.replace(out / "ckpt.tmp", cp)

    for ep in range(ep0, a.epochs):
        t_ep = time.time()
        perm = np.random.default_rng(a.seed * 100 + ep).permutation(train_rows)
        n_b = len(perm) // a.bs
        batches = [perm[i * a.bs:(i + 1) * a.bs] for i in range(b0 if ep == ep0 else 0, n_b)]
        tl, ta, nb = 0.0, 0.0, 0
        use_geo = getattr(model, "use_geo", False)
        for bi, batch in enumerate(Loader(data, batches), start=(b0 if ep == ep0 else 0)):
            rows_b, z, tu, tok, col, mask, pt, hd = to_dev_t2(batch, dev, keep_min=a.keep_min, gen=gen)
            y = torch.from_numpy(lab[rows_b]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb = model(z, tu, tok, col, mask, pt, hd) if use_geo else model(z, tu, tok, col, mask)
                loss, acc = head(emb, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            tl += loss.item()
            ta += acc.item()
            nb += 1
            if stop[0] or (a.max_steps and step >= a.max_steps):
                save_ckpt(ep, bi + 1)
                print(f"paused at ep {ep} batch {bi + 1} step {step}", flush=True)
                return
            if time.time() - t_ckpt >= a.ckpt_min * 60:
                save_ckpt(ep, bi + 1)
                t_ckpt = time.time()
        ev = eval_ho(base_only=False)
        rec = {"epoch": ep + 1, "step": step, "sec": round(time.time() - t_ep, 1),
               "loss": round(tl / max(nb, 1), 4), "train_acc": round(ta / max(nb, 1), 4), **ev}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if a.save_last or ev["ho_top1"] > best_ho:
            best_ho = ev["ho_top1"]
            torch.save({
                "model": model.state_dict(), "head": head.state_dict(),
                "step": step, "epoch": ep + 1, "ho_top1": best_ho,
                "cls_players": cls_players, "no_val": a.no_val, "args": vars(a),
            }, out / "best.tmp")
            os.replace(out / "best.tmp", out / "best.pt")
        save_ckpt(ep + 1, 0)
        b0 = 0
        t_ckpt = time.time()

    (out / "train_done.json").write_text(json.dumps({"best_ho": best_ho, "log": log}, indent=1))
    print(f"train complete: best ho_top1={best_ho:.4f}", flush=True)


def cmd_embed(a):
    dev = "cuda"
    out = Path(a.out)
    sd = torch.load(out / "best.pt", map_location=dev, weights_only=False)
    sa = sd["args"]
    d = np.load(a.data)
    moves, group = d["moves"], d["group"]
    hd_all = d["hd"] if "hd" in d.files else None
    black = d["black"].astype(bool)
    uval = np.unique(d["val_rows"])
    player = np.load(a.players)
    cls_players, cls_of, lab, _, ho = make_gallery(group, player, a.no_val, sa["min_games"], sa["ho_min"])
    assert np.array_equal(sd["cls_players"], cls_players), "best.pt gallery mismatch"

    model = make_seqagg(d=sa["d"], layers=sa["layers"], ff=sa.get("ff", 4 * sa["d"]), drop=sa["drop"],
                        alpha=sa["alpha"], use_tok=not sa["no_tok"],
                        att_heads=sa.get("att_heads", 1), use_geo=sa.get("geo", False)).to(dev)
    model.load_state_dict(sd["model"])
    model.eval()
    W = F.normalize(sd["head"]["W"].float(), dim=-1).cpu().numpy()
    sub_k = int(sa.get("sub_k", 1))
    if sub_k > 1:
        W = W.reshape(len(cls_players), sub_k, -1).mean(axis=1)
        W /= np.linalg.norm(W, axis=-1, keepdims=True) + 1e-8
    np.savez(out / "classes.npz", W=W, cls_players=cls_players, ho=ho, ho_lab=lab[ho],
             s=30.0, step=sd["step"], no_val=a.no_val)

    data_own = make_data(Path(a.dump_own), moves, (1 - black.astype(np.int64)), hd=hd_all) if a.dump_own else None
    data_opp = make_data(Path(a.dump_opp), moves, black.astype(np.int64), hd=hd_all) if a.dump_opp else None

    g0_rows = np.flatnonzero(group == 0)
    g1_rows = np.flatnonzero(group == 1)
    test_rows = np.flatnonzero(group >= 2)

    sets = []
    if data_own is not None:
        sets += [("ho", ho, data_own), ("valq_own", uval, data_own), ("test_own", test_rows, data_own),
                 ("valall_own", g1_rows, data_own)]
        sets += [(f"trall_own_{j}", part, data_own) for j, part in enumerate(np.array_split(g0_rows, 8))]
    if data_opp is not None:
        sets += [("valq_opp", uval, data_opp), ("test_opp", test_rows, data_opp)]
        sets += [(f"trall_opp_{j}", part, data_opp) for j, part in enumerate(np.array_split(g0_rows, 8))]

    want = set(a.sets.split(",")) if a.sets else None
    for name, r, dat in sets:
        p = out / f"pred_{name}.npz"
        if p.exists() or (want is not None and name not in want):
            continue
        t = time.time()
        e = embed_rows_t2(model, dat, r, dev, bs=1024)
        np.savez(out / f"tmp_{name}.npz", rows=r, emb=e.astype(np.float16))
        os.replace(out / f"tmp_{name}.npz", p)
        msg = f"{name}: {len(r)} rows, {time.time() - t:.1f}s"
        if name == "ho":
            top = (e @ W.T).argmax(1)
            msg += f"; closed-set top1 {(top == lab[r]).mean():.4f}"
        print(msg, flush=True)
    print("embed complete", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "train", "embed"])
    ap.add_argument("--data", default="task2_seq.npz")
    ap.add_argument("--players", default="task2_player.npy")
    ap.add_argument("--out", required=True)
    # dump
    ap.add_argument("--ckpt", default="../kgft/b18c384nbt-humanv0.ckpt")
    ap.add_argument("--kgpy", default="../kgft/kg/python")
    ap.add_argument("--init", default="")
    ap.add_argument("--side", choices=["own", "opp"], default="own")
    ap.add_argument("--embed_k", type=int, default=96)
    ap.add_argument("--embed_seed", type=int, default=12345)
    ap.add_argument("--ebs", type=int, default=768)
    ap.add_argument("--no_compile", action="store_true")
    # train
    ap.add_argument("--dump", default="runs/t2dump_own")
    ap.add_argument("--no_val", action="store_true")
    ap.add_argument("--min_games", type=int, default=4)
    ap.add_argument("--ho_min", type=int, default=6)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--ff", type=int, default=0, help="FFN dim (0 = auto from --init or 4*d)")
    ap.add_argument("--att_heads", type=int, default=1)
    ap.add_argument("--geo", action="store_true")
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--no_tok", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w_lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--sub_k", type=int, default=1)
    ap.add_argument("--keep_min", type=int, default=16)
    ap.add_argument("--ckpt_min", type=float, default=8.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--save_last", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    # embed
    ap.add_argument("--dump_own", default="")
    ap.add_argument("--dump_opp", default="")
    ap.add_argument("--sets", default="")
    a = ap.parse_args()
    if a.cmd == "dump":
        cmd_dump(a)
    elif a.cmd == "train":
        cmd_train(a)
    else:
        cmd_embed(a)


if __name__ == "__main__":
    main()
