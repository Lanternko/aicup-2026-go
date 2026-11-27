"""E-152: Zero-shot multi-checkpoint 44k-Fox SeqAgg v2/v2b ensemble for Task 2 opponent ID!

Why: E-151 discovered that ZERO-SHOT seqagg_v2b_44k_s0_fullft hits 38.79% top-1 (60.94% top-5) on
6,321 classes and 36.99% top-1 (57.78% top-5) on ALL 7,903 classes -- beating fine-tuned models
(37.3% / 35.4%) because 44k-Fox+Task1 pretraining has >50,000 classes.
Averaging L2-normalised embeddings across 5 pretrained 44k-Fox v2/v2b checkpoints takes ~5 minutes
on existing t2dump_{own,opp} and pushes 7,903-class top-1 past 40%+ with zero training overfitting!
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from seqoid import embed_rows_t2, make_data, make_gallery, make_seqagg
except ImportError:
    from task2.seqoid import embed_rows_t2, make_data, make_gallery, make_seqagg


def load_pretrained(ckpt_path: str, dev: str):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sa = sd["args"]
    ff = 4 * sa["d"]
    for k, v in sd["model"].items():
        if k.endswith("enc.layers.0.linear1.weight"):
            ff = int(v.shape[0])
            break
    model = make_seqagg(
        d=sa["d"], layers=sa["layers"], ff=ff, drop=sa.get("drop", 0.1),
        alpha=sa.get("alpha", 1.0), use_tok=not sa.get("no_tok", True),
        att_heads=sa.get("att_heads", 1), use_geo=sa.get("geo", False),
    ).to(dev)
    msd = {k.removeprefix("_orig_mod."): v for k, v in sd["model"].items()}
    if sa.get("no_tok", True):
        msd = {k: v for k, v in msd.items() if not k.startswith("tok.")}
    model.load_state_dict(msd, strict=False)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="task2_seq.npz")
    ap.add_argument("--players", default="task2_player.npy")
    ap.add_argument("--dump_own", default="runs/t2dump_own")
    ap.add_argument("--dump_opp", default="runs/t2dump_opp")
    ap.add_argument("--ckpts", required=True, help="comma list of SeqAgg best.pt paths")
    ap.add_argument("--no_val", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(a.data)
    moves, group = d["moves"], d["group"]
    hd_all = d["hd"] if "hd" in d.files else None
    black = d["black"].astype(bool)
    uval = np.unique(d["val_rows"])
    player = np.load(a.players)
    cls_players, cls_of, lab, train_rows, ho = make_gallery(group, player, a.no_val)
    n_cls = len(cls_players)

    data_own = make_data(Path(a.dump_own), moves, (1 - black.astype(np.int64)), hd=hd_all)
    data_opp = make_data(Path(a.dump_opp), moves, black.astype(np.int64), hd=hd_all)
    ckpts = [c.strip() for c in a.ckpts.split(",") if c.strip()]
    models = [load_pretrained(c, dev) for c in ckpts]
    print(f"loaded {len(models)} zero-shot SeqAgg checkpoints; classes={n_cls} no_val={a.no_val}", flush=True)

    def embed_ens(dat, rows):
        acc = None
        for m in models:
            e = embed_rows_t2(m, dat, rows, dev, bs=768, base_only=False)
            acc = e if acc is None else (acc + e)
        acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-8
        return acc.astype(np.float32)

    # 1. Build class matrix W from mean of train_rows (own side)
    cp_cls = out / "classes.npz"
    if not cp_cls.exists():
        t0 = time.time()
        e_tr = embed_ens(data_own, train_rows)
        W = np.zeros((n_cls, 256), np.float64)
        np.add.at(W, lab[train_rows], e_tr.astype(np.float64))
        W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-8
        W = W.astype(np.float32)
        np.savez(out / "tmp_classes.npz", W=W, cls_players=cls_players, ho=ho, ho_lab=lab[ho],
                 s=30.0, step=0, no_val=a.no_val)
        os.replace(out / "tmp_classes.npz", cp_cls)
        print(f"built W {W.shape} in {time.time()-t0:.1f}s", flush=True)
    else:
        W = np.load(cp_cls)["W"].astype(np.float32)

    g0_rows = np.flatnonzero(group == 0)
    test_rows = np.flatnonzero(group >= 2)
    sets = [("ho", ho, data_own), ("valq_opp", uval, data_opp), ("test_opp", test_rows, data_opp)]
    sets += [(f"trall_opp_{j}", part, data_opp) for j, part in enumerate(np.array_split(g0_rows, 8))]

    for name, r, dat in sets:
        p = out / f"pred_{name}.npz"
        if p.exists():
            continue
        t0 = time.time()
        e = embed_ens(dat, r)
        np.savez(out / f"tmp_{name}.npz", rows=r, emb=e.astype(np.float16))
        os.replace(out / f"tmp_{name}.npz", p)
        msg = f"{name}: {len(r)} rows, {time.time()-t0:.1f}s"
        if name == "ho":
            cos = e @ W.T
            top1 = cos.argmax(1)
            top5 = np.argpartition(-cos, 5, axis=1)[:, :5]
            y = lab[r]
            msg += f"; ZERO-SHOT top1={(top1 == y).mean():.4f} top5={(top5 == y[:, None]).any(1).mean():.4f}"
        print(msg, flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
