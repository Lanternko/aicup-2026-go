"""Frozen KataGo humanv0 trunk features for every Task 2 game -> extra set-model embedding (Fable consult 2 Q4/Q5 #2).

    # on the GPU box, in aicup-go-task2/ next to kgft.py
    python trunkfeat.py dump --seq task2_seq.npz --set setkfl/set_pfkfxa.npz \
        --ckpt ../kgft/b18c384nbt-humanv0.ckpt --kgpy ../kgft/kg/python --out runs/trunk_t2
    python trunkfeat.py emb --seq task2_seq.npz --set setkfl/set_pfkfxa.npz --pca runs/trunk_t2_pca.npz \
        --emb_in setkfl/set_emb.npz --emb_out setkfl/set_embT.npz

Same per-game features as Task 1's ``trunkprobe.py`` (E-113, +0.022 there): K=48 of the target player's own
positions, the final trunk vector at the played point plus its board mean (384 + 384), averaged over the
three phases (K sorted positions split in thirds) = 2304 numbers, then a 256-d PCA fitted on training games.
The original humanv0 net never saw competition data, so training, validation and test games get the same
features without cross-fitting (L-004/L-005). ``emb`` appends the PCA to the rank policies' embedding that
``run_set.sh`` already feeds the set model (``set_emb.npz``), aligned to the set data's rows.

Resumable (gq spec 6.5): ``dump`` writes one part per ``--part`` games (tmp file + os.replace) into
``<out>.parts/`` and skips existing parts on rerun; a SIGTERM loses at most the part in progress (~1-2 min).
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import kgft as KG
from boards import PAD


class Trunk(torch.nn.Module):
    def __init__(self, r: KG.KGRank):
        super().__init__()
        self.r = r

    def forward(self, sp, gl, meta):
        r = self.r
        mask = sp[:, 0:1]
        msh = mask.sum((2, 3), keepdim=True)
        ms = mask.sum()
        out = r.conv_spatial(sp) + r.linear_global(gl)[..., None, None] + r.metadata_encoder(meta, None)[..., None, None]
        for blk in r.blocks:
            out = blk(out, mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)
        return r.act_trunkfinal(r.norm_trunkfinal(out, mask=mask, mask_sum=ms))  # [P, 384, 19, 19]


def set_rows(seq, setf):
    """Row ids (task2_seq order) of the set data's training games, its validation games and the test games."""
    s, z = np.load(seq), np.load(setf)
    return z["tr_rows"], np.unique(s["val_rows"]), np.flatnonzero(s["group"] >= 2)


def own_turns(moves, black, K, seed):
    """K sorted turns among the target player's own moves (repeats if fewer; turn 0/1 if the game has none)."""
    n_turns = (moves != PAD).sum(1)
    rng = np.random.default_rng(seed)
    out = np.empty((len(moves), K), np.int32)
    for g in range(len(moves)):
        own = np.arange(0 if black[g] else 1, n_turns[g], 2)
        if len(own) == 0:
            own = np.array([min(0 if black[g] else 1, max(n_turns[g] - 1, 0))])
        out[g] = np.sort(rng.choice(own, K, replace=len(own) < K))
    return out


def dump(a):
    tr, uval, te = set_rows(a.seq, a.set)
    rows = np.unique(np.concatenate([tr, uval, te]))
    d = np.load(a.seq)
    moves_all, black_all = d["moves"], d["black"] == 1
    pdir = Path(a.out + ".parts")
    pdir.mkdir(parents=True, exist_ok=True)
    n_parts = (len(rows) + a.part - 1) // a.part
    todo = [i for i in range(n_parts) if not (pdir / f"part_{i:04d}.npz").exists()]
    if a.max_parts:  # smoke test: a few parts, no PCA
        todo = todo[:a.max_parts]
    print(f"{len(rows)} games ({len(tr)} train, {len(uval)} val, {len(te)} test), {n_parts} parts, "
          f"{len(todo)} to do", flush=True)
    dev = "cuda"
    K, third = a.K, a.K // 3
    if todo:
        net = Trunk(KG.KGRank(KG.load_kg(a.ckpt, a.kgpy, dev))).to(dev).eval().to(memory_format=torch.channels_last)
        mrows = KG.meta_rows(a.kgpy, dev)
        pool = ThreadPoolExecutor(1)  # builds the next chunk's boards on the CPU while the GPU runs this one

        def build(r, seed):
            return KG.kg_build_keeps(moves_all[r], own_turns(moves_all[r], black_all[r], K, seed))

        @torch.no_grad()
        def forward(arr):
            G = arr[0].shape[0]
            board_t, mv_t, prev_t, ko_t, tn_t = (torch.from_numpy(np.ascontiguousarray(x.reshape(G * K, *x.shape[2:])))
                                                 .to(dev) for x in arr)
            outs = []
            for i in range(0, G * K, a.ebs):
                s = slice(i, i + a.ebs)
                sp, gl, me = KG.kg_inputs(board_t[s], prev_t[s], ko_t[s], tn_t[s], mrows)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = net(sp.contiguous(memory_format=torch.channels_last), gl, me).float().flatten(2)
                m = mv_t[s].long().clamp(max=360)
                at = h.gather(2, m[:, None, None].expand(-1, h.shape[1], 1))[..., 0]
                outs.append(torch.cat([at, h.mean(2)], 1))
            f = torch.cat(outs).view(G, K, 768)
            ph = torch.stack([f[:, :third].mean(1), f[:, third:2 * third].mean(1), f[:, 2 * third:].mean(1)], 1)
            return ph.reshape(G, -1).cpu().numpy().astype(np.float16)

        t0, done = time.time(), 0
        for i in todo:
            r = rows[i * a.part:(i + 1) * a.part]
            chunks = [r[j:j + a.games] for j in range(0, len(r), a.games)]
            fut = pool.submit(build, chunks[0], i)
            feats = []
            for c in range(len(chunks)):
                arr = fut.result()
                if c + 1 < len(chunks):
                    fut = pool.submit(build, chunks[c + 1], i * 1000 + c + 1)
                feats.append(forward(arr))
            np.savez(pdir / "tmp.npz", rows=r, feat=np.concatenate(feats))
            os.replace(pdir / "tmp.npz", pdir / f"part_{i:04d}.npz")
            done += len(r)
            print(f"part {i + 1}/{n_parts}: {done * K / (time.time() - t0):.0f} pos/s, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    if a.max_parts:
        return

    # PCA on training games (standardised), applied to every game
    feat = np.zeros((len(rows), 3 * 768), np.float16)
    for i in range(n_parts):
        p = np.load(pdir / f"part_{i:04d}.npz")
        assert np.array_equal(p["rows"], rows[i * a.part:(i + 1) * a.part]), f"part {i} rows differ"
        feat[i * a.part:(i + 1) * a.part] = p["feat"]
    fit = np.random.default_rng(0).choice(np.searchsorted(rows, tr), min(a.n_fit, len(tr)), replace=False)
    Xf = torch.from_numpy(feat[np.sort(fit)].astype(np.float32)).to(dev)
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    _, S, Vt = torch.linalg.svd((Xf - mu) / sd, full_matrices=False)
    ev = (S ** 2 / (S ** 2).sum())[:a.n_pca].sum().item()
    V = Vt[:a.n_pca].T
    P = np.zeros((len(rows), a.n_pca), np.float16)
    for i in range(0, len(rows), 50000):
        X = torch.from_numpy(feat[i:i + 50000].astype(np.float32)).to(dev)
        P[i:i + 50000] = (((X - mu) / sd) @ V).cpu().numpy().astype(np.float16)
    out = a.out + "_pca.npz"
    np.savez(out + ".tmp.npz", rows=rows, pca=P, explained=ev)
    os.replace(out + ".tmp.npz", out)
    print(f"wrote {out}: {P.shape}, {a.n_pca} PCs explain {ev:.3f} of the variance", flush=True)


def emb(a):
    tr, uval, te = set_rows(a.seq, a.set)
    p = np.load(a.pca)
    rows, P = p["rows"], p["pca"]

    def take(r):
        i = np.searchsorted(rows, r)
        assert (rows[i] == r).all()
        return P[i].astype(np.float32)

    e = np.load(a.emb_in)
    parts = {"tr_E": take(tr)}
    for f in (0, 1):
        parts[f"val_E_f{f}"] = take(uval)
        parts[f"te_E_f{f}"] = take(te)
    out = {}
    for k, v in parts.items():
        assert len(e[k]) == len(v), (k, e[k].shape, v.shape)
        out[k] = v if a.trunk_only else np.concatenate([e[k].astype(np.float32), v], 1)
    np.savez(a.emb_out + ".tmp.npz", **out)
    os.replace(a.emb_out + ".tmp.npz", a.emb_out)
    print(f"wrote {a.emb_out}: " + ", ".join(f"{k} {v.shape}" for k, v in out.items()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "emb"])
    ap.add_argument("--seq", default="task2_seq.npz")
    ap.add_argument("--set", default="setkfl/set_pfkfxa.npz", help="set data whose tr_rows define the training games")
    ap.add_argument("--ckpt", default="../kgft/b18c384nbt-humanv0.ckpt")
    ap.add_argument("--kgpy", default="../kgft/kg/python")
    ap.add_argument("--out", default="runs/trunk_t2")
    ap.add_argument("--K", type=int, default=48)
    ap.add_argument("--part", type=int, default=2000, help="games per saved part")
    ap.add_argument("--games", type=int, default=128, help="games per CPU board-building chunk")
    ap.add_argument("--ebs", type=int, default=768, help="positions per forward pass")
    ap.add_argument("--n_pca", type=int, default=256)
    ap.add_argument("--n_fit", type=int, default=60000, help="training games the PCA is fitted on")
    ap.add_argument("--pca", default="runs/trunk_t2_pca.npz")
    ap.add_argument("--emb_in", default="setkfl/set_emb.npz")
    ap.add_argument("--emb_out", default="setkfl/set_embT.npz")
    ap.add_argument("--max_parts", type=int, default=0, help="dump: stop after this many parts (smoke test)")
    ap.add_argument("--trunk_only", action="store_true", help="emb: write only the trunk PCA (no set_emb columns)")
    a = ap.parse_args()
    dump(a) if a.cmd == "dump" else emb(a)


if __name__ == "__main__":
    main()
