"""Task 2 opponent identification (E-139): which training player is the opponent of a question's game?

    python oppid.py train --data task2_seq.npz --players task2_player.npy --out runs/oppid_g --no_val \
        --init runs/kgid1/best.pt
    python oppid.py predict --data task2_seq.npz --players task2_player.npy --out runs/oppid_g --no_val

Why: about 80% / 60% / 40% of the opponents in validation / public / private questions are training players
(E-056), and a correctly identified opponent's rank is within +-1 of the target's almost always. The exact-opening
fingerprint only recalls ~20% of them; the Task 1 style check that closed this line (E-040) used an LDA with 8.6%
single-game top-1. Here the Task 1 kgid model (KataGo human-SL trunk, own-position vectors -> 256-d game embedding)
is trained closed-set, CosFace over the training players themselves, then run on the *opponent's* positions.

``--no_val`` (the gate model): classes = the non-validation players only, so validation questions measure the
gain honestly; without it (the final model) all training players are classes. One random game of every class with
>= --ho_min games is held out (never trained on): closed-set top-1 and the confidence calibration come from it.

``train`` is resumable (gq spec 6.5): ckpt.pt at chunk ends at least every --ckpt_min minutes; SIGTERM saves and
exits; rerunning the same command continues at the next chunk. ``predict`` writes one pred_<set>.npz per row set
(rows + float16 game embeddings) and skips the sets already written, plus classes.npz (normalised class matrix W,
class -> player index, held-out rows, CosFace scale). Row sets: ho (held-out games, own side), valq_opp / valq_own
(validation-question games), test_opp / test_own, tr_opp (a sample of training games, opponent side),
valx_opp / valx_own (validation players' other games; with --no_val their own side is out-of-gallery).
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
import torch.nn.functional as F

try:
    import kgft as KG
    from kgid import CosFace, KGId
except ImportError:  # local checkout
    from task1.kgid import CosFace, KGId
    from task2 import kgft as KG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--players", required=True, help="task2_player.npy: player index per row (-1 test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="../kgft/b18c384nbt-humanv0.ckpt")
    ap.add_argument("--kgpy", default="../kgft/kg/python")
    ap.add_argument("--init", default="", help="kgid best.pt (trunk + projection head)")
    ap.add_argument("--init_head", action="store_true",
                    help="train: also load the CosFace class matrix from --init (same gallery), to continue a run")
    ap.add_argument("--sets", default="", help="predict: comma list of row sets to write (default all)")
    ap.add_argument("--freeze", type=int, default=8)
    ap.add_argument("--no_val", action="store_true", help="gate model: validation players are not classes")
    ap.add_argument("--min_games", type=int, default=4, help="players with fewer gallery games are not classes")
    ap.add_argument("--ho_min", type=int, default=6, help="classes with at least this many games hold one out")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--ebs", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--eval_k", type=int, default=48)
    ap.add_argument("--embed_k", type=int, default=48)
    ap.add_argument("--n_tr", type=int, default=60000, help="predict: training games sampled for tr_opp")
    ap.add_argument("--n_valx", type=int, default=15000, help="predict: validation players' other games sampled")
    ap.add_argument("--pred_max", type=int, default=0, help="smoke test: rows per predict set")
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test: total steps")
    ap.add_argument("--stop_after", type=int, default=0, help="smoke test: pause (as SIGTERM) after n steps")
    ap.add_argument("--max_train", type=int, default=0, help="smoke test: subsample training games")
    ap.add_argument("--ckpt_min", type=float, default=10.0)
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(a.data)
    moves, group = d["moves"], d["group"]
    black = d["black"].astype(bool)
    player = np.load(a.players)
    assert len(player) == len(group) and (player[group < 2] >= 0).all() and (player[group >= 2] < 0).all()
    n_turns_all = (moves != KG.PAD).sum(1)
    uval = np.unique(d["val_rows"])
    mrows = KG.meta_rows(a.kgpy, dev)

    # gallery, classes, held-out games (deterministic: independent of --seed and of the smoke flags)
    gal = (group == 0) if a.no_val else (group < 2)
    cnt = np.bincount(player[gal], minlength=player.max() + 1)
    cls_players = np.flatnonzero(cnt >= a.min_games)
    cls_of = np.full(len(cnt) + 1, -1, np.int64)  # the extra slot catches player -1
    cls_of[cls_players] = np.arange(len(cls_players))
    lab = np.where(gal, cls_of[player], -1)
    rows = np.flatnonzero(lab >= 0)
    order = rows[np.argsort(lab[rows], kind="stable")]
    ls = lab[order]
    starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
    cnts = np.diff(np.r_[starts, len(order)])
    off = (np.random.default_rng(20261119).random(len(starts)) * cnts).astype(np.int64)
    ho = np.sort(order[starts + off][cnts >= a.ho_min])
    train_rows = np.setdiff1d(rows, ho)
    if a.max_train:
        train_rows = np.random.default_rng(0).choice(train_rows, a.max_train, replace=False)
    n_cls = len(cls_players)
    lab_t = torch.from_numpy(lab).to(dev)

    model = KGId(KG.load_kg(a.ckpt, a.kgpy, "cpu"), freeze=a.freeze).to(dev).to(memory_format=torch.channels_last)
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
            if n < a.ebs:  # fixed shape for the compiled graph
                p = a.ebs - n
                sp, gl, me = (torch.cat([t, t[:1].expand(p, *t.shape[1:])]) for t in (sp, gl, me))
                m = torch.cat([m, m[:1].expand(p)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zs.append(fwd(sp.contiguous(memory_format=torch.channels_last), gl, me, m)[:n].float())
        return torch.cat(zs)

    @torch.no_grad()
    def embed(r_all, opp, K, seed):
        """rows -> L2-normalised game embeddings [n, 256] (cpu) of the row player (or, opp, of the opponent):
        mean over K random positions before that side's moves. Games where that side never moves -> zeros."""
        was = model.training
        model.eval()
        res = []
        for g0 in range(0, len(r_all), 2000):
            r = r_all[g0:g0 + 2000]
            side_black = black[r] ^ bool(opp)
            ok = n_turns_all[r] >= np.where(side_black, 1, 2)
            z = positions(KG.kg_build(moves[r], np.where(ok, side_black, True), K, seed=seed + g0, side="own"))
            z = F.normalize(z.view(len(r), K, -1).mean(1), dim=-1)
            z[torch.from_numpy(~ok).to(dev)] = 0
            res.append(z.cpu())
        model.train(was)
        return torch.cat(res)

    if a.cmd == "predict":
        sd = torch.load(out / "best.pt", map_location=dev, weights_only=False)
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd["model"].items()})
        assert np.array_equal(sd["cls_players"], cls_players), "best.pt was trained with another gallery"
        W = F.normalize(sd["cosface"]["W"].float(), dim=-1).cpu().numpy()
        np.savez(out / "classes.npz", W=W, cls_players=cls_players, ho=ho, ho_lab=lab[ho], s=30.0,
                 step=sd["step"], no_val=a.no_val)
        rng = np.random.default_rng(7)
        g0_rows, g1x = np.flatnonzero(group == 0), np.setdiff1d(np.flatnonzero(group == 1), uval)
        tr = np.sort(rng.choice(g0_rows, min(a.n_tr, len(g0_rows)), replace=False))
        vx = np.sort(rng.choice(g1x, min(a.n_valx, len(g1x)), replace=False))
        test = np.flatnonzero(group >= 2)
        sets = [("ho", ho, 0), ("valq_opp", uval, 1), ("test_opp", test, 1), ("tr_opp", tr, 1), ("valx_opp", vx, 1),
                ("valq_own", uval, 0), ("test_own", test, 0), ("valx_own", vx, 0)]
        # every training game, opponent side, in 8 parts (E-145 set-model features); only when named in --sets
        sets += [(f"trall_opp_{j}", part, 1) for j, part in enumerate(np.array_split(g0_rows, 8))]
        want = set(a.sets.split(",")) if a.sets else None
        for i, (name, r, opp) in enumerate(sets):
            p = out / f"pred_{name}.npz"
            if p.exists() or (name not in want if want is not None else name.startswith("trall")):
                continue
            if a.pred_max:
                r = r[:a.pred_max]
            t = time.time()
            e = embed(r, opp, a.embed_k, 5000 + 1000003 * i)
            np.savez(out / f"tmp_{name}.npz", rows=r, emb=e.numpy().astype(np.float16))
            os.replace(out / f"tmp_{name}.npz", p)
            msg = f"{name}: {len(r)} rows, {time.time() - t:.0f}s"
            if name == "ho":
                top = (e.numpy() @ W.T).argmax(1)
                msg += f"; closed-set top1 {(top == lab[r]).mean():.4f}"
            print(msg, flush=True)
        print("predict complete", flush=True)
        return

    # ---------------------------------------------------------------- train
    if (out / "train_done.json").exists():
        print(f"{out}/train_done.json exists; nothing to do", flush=True)
        return
    head = CosFace(256, n_cls, m=a.margin).to(dev)
    trunk_p = [p for p in model.blocks[a.freeze:].parameters()] + list(model.norm_trunkfinal.parameters())
    head_p = list(model.head.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW([{"params": trunk_p, "lr": a.lr}, {"params": head_p, "lr": a.head_lr}], weight_decay=a.wd)
    nch = math.ceil(len(train_rows) / a.chunk)
    perms = {ep: np.random.default_rng(a.seed * 100 + ep).permutation(train_rows) for ep in range(a.epochs)}
    chunks = [(ep, j) for ep in range(a.epochs) for j in range(nch)]
    spe = sum(min(a.chunk, len(train_rows) - j * a.chunk) // a.games for j in range(nch))
    total = a.max_steps or spe * a.epochs
    warm = max(1, min(2000, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    step, k0, log = 0, 0, []
    cp = out / "ckpt.pt"
    if cp.exists():
        sd = torch.load(cp, map_location=dev, weights_only=False)
        model.load_state_dict(sd["model"]), head.load_state_dict(sd["cosface"])
        opt.load_state_dict(sd["opt"]), sched.load_state_dict(sd["sched"])
        step, k0, log = sd["step"], sd["next_k"], sd["log"]
        print(f"resumed from {cp}: step {step}, next chunk {k0}/{len(chunks)}", flush=True)
    elif a.init:
        sd0 = torch.load(a.init, map_location=dev, weights_only=False)
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd0["model"].items()})
        if a.init_head:
            assert np.array_equal(sd0["cls_players"], cls_players), "--init_head: another gallery"
            head.load_state_dict(sd0["cosface"])
        print(f"init from {a.init} (step {sd0['step']}){' with class matrix' if a.init_head else ''}", flush=True)
    print(f"train games {len(train_rows)} classes {n_cls} held-out {len(ho)}; "
          f"trainable {sum(p.numel() for p in trunk_p + head_p) / 1e6:.1f}M; {spe} steps/epoch, {total} total",
          flush=True)

    def save_ckpt(next_k):
        torch.save({"model": model.state_dict(), "cosface": head.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step, "next_k": next_k, "log": log}, out / "ckpt.tmp")
        os.replace(out / "ckpt.tmp", cp)

    @torch.no_grad()
    def evaluate():
        t = time.time()
        r = ho if not a.max_steps else ho[:2000]
        cos = embed(r, 0, a.eval_k, 999).to(dev) @ F.normalize(head.W.float(), dim=-1).T
        y = lab_t[torch.from_numpy(r).to(dev)]
        top5 = cos.topk(5, dim=1).indices
        conf, arg = F.softmax(head.s * cos, 1).max(1)
        hit = arg == y
        res = {"ho_top1": hit.float().mean().item(), "ho_top5": (top5 == y[:, None]).any(1).float().mean().item()}
        for th in (0.5, 0.8):
            m = conf > th
            res[f"share_p>{th}"] = m.float().mean().item()
            res[f"prec_p>{th}"] = hit[m].float().mean().item() if m.any() else float("nan")
        return {k: round(v, 4) for k, v in res.items()} | {"eval_sec": round(time.time() - t)}

    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    ready = {}

    def prep(k):
        ep, j = chunks[k]
        r = perms[ep][j * a.chunk:(j + 1) * a.chunk]
        ready[k] = KG.kg_build(moves[r], black[r], a.K, seed=1000 + a.seed * 1000 + ep * 100 + j, side="own") + [lab[r]]

    if k0 < len(chunks):
        prep(k0)
    step0, t0, last_save = step, time.time(), time.time()
    tl = ta = nl = 0.0
    n_skip = 0
    for k in range(k0, len(chunks)):
        ep, j = chunks[k]
        board, mv, prev, ko, tn, y = (torch.from_numpy(np.ascontiguousarray(x)).to(dev) for x in ready.pop(k))
        th = threading.Thread(target=prep, args=(k + 1,)) if k + 1 < len(chunks) else None
        if th:
            th.start()
        G = len(y)
        perm = torch.randperm(G, device=dev)
        paused = finished = False
        for i in range(G // a.games):
            gi = perm[i * a.games:(i + 1) * a.games]
            fl = lambda x: x[gi].reshape(-1, *x.shape[2:])
            sp, gl, me = KG.kg_inputs(fl(board), fl(prev), fl(ko), fl(tn), mrows)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zp = fwd(sp.contiguous(memory_format=torch.channels_last), gl, me, fl(mv))
            z = F.normalize(zp.float().view(a.games, a.K, -1).mean(1), dim=-1)
            loss, acc = head(z, y[gi])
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
                      f"skip {n_skip} {el:.0f}s {(step - step0) * a.games * a.K / el:.0f} pos/s", flush=True)
            if step >= total:
                finished = True
                break
            if stop[0] or (a.stop_after and step - step0 >= a.stop_after):
                paused = True
                break
        del board, mv, prev, ko, tn, y
        if th:
            th.join()
        if paused:
            save_ckpt(k + 1)
            print(f"paused at step {step} (SIGTERM or --stop_after); rerun the same command to continue", flush=True)
            return
        if j == nch - 1 or finished:
            rec = {"step": step, "epoch": ep + 1, "loss": round(tl / max(nl, 1), 4),
                   "train_acc": round(ta / max(nl, 1), 3), "sec": round(time.time() - t0), **evaluate()}
            tl = ta = nl = 0.0
            log.append(rec)
            print(json.dumps(rec), flush=True)
            (out / "log.json").write_text(json.dumps(log, indent=1))
            torch.save({"model": model.state_dict(), "cosface": head.state_dict(), "args": vars(a), "step": step,
                        "cls_players": cls_players}, out / "best.tmp")
            os.replace(out / "best.tmp", out / "best.pt")
        if finished:
            break
        if j == nch - 1 or time.time() - last_save > a.ckpt_min * 60:
            save_ckpt(k + 1)
            last_save = time.time()
    (out / "train_done.json").write_text(json.dumps(log[-1] if log else {}))
    print("train complete", flush=True)


if __name__ == "__main__":
    main()
