"""Frozen KataGo human-SL trunk features per game (GPU box; run from the Task 2 dir next to kgft.py).

    python trunkprobe.py --seq ../aicup-go-task1/task1v2_seq.npz --rows probe_rows.npy \
        --ckpt ../kgft/b18c384nbt-humanv0.ckpt --kgpy ../kgft/kg/python --out probe_trunk.npz

The original humanv0 net (never trained on competition data, so no cross-fitting is needed; cf. L-004/L-005)
sees K of the row player's own positions per game. Per position: the final trunk vector at the played point
plus the board-mean trunk vector (384 + 384). Each game -> 3 phase means (its K sorted positions split in
thirds) = 2304 numbers. Writes ``rows`` and ``feat`` (float16) plus a 256-d PCA of it (``pca``).
"""
from __future__ import annotations

import argparse
import time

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--kgpy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=48)
    ap.add_argument("--games", type=int, default=128, help="games per CPU board-building chunk")
    ap.add_argument("--ebs", type=int, default=768, help="positions per forward pass")
    ap.add_argument("--n_pca", type=int, default=256)
    a = ap.parse_args()
    dev = "cuda"
    d = np.load(a.seq)
    rows = np.load(a.rows)
    moves = d["moves"][rows]
    black = d["own"][rows] == 0
    net = Trunk(KG.KGRank(KG.load_kg(a.ckpt, a.kgpy, dev))).to(dev).eval()
    net = net.to(memory_format=torch.channels_last)
    mrows = KG.meta_rows(a.kgpy, dev)
    K, third = a.K, a.K // 3
    feat = np.zeros((len(rows), 3 * 768), np.float16)
    t0 = time.time()
    for g0 in range(0, len(rows), a.games):
        sl = slice(g0, g0 + a.games)
        board, mv, prev, ko, tn = KG.kg_build(moves[sl], black[sl], K, seed=0, side="own")
        G = board.shape[0]
        arrs = [torch.from_numpy(np.ascontiguousarray(x.reshape(G * K, *x.shape[2:]))).to(dev)
                for x in (board, mv, prev, ko, tn)]
        board_t, mv_t, prev_t, ko_t, tn_t = arrs
        outs = []
        with torch.no_grad():
            for i in range(0, G * K, a.ebs):
                s = slice(i, i + a.ebs)
                sp, gl, me = KG.kg_inputs(board_t[s], prev_t[s], ko_t[s], tn_t[s], mrows)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = net(sp.contiguous(memory_format=torch.channels_last), gl, me).float()  # [p,384,19,19]
                h = h.flatten(2)  # [p, 384, 361]
                m = mv_t[s].long().clamp(max=360)
                at = h.gather(2, m[:, None, None].expand(-1, h.shape[1], 1))[..., 0]
                outs.append(torch.cat([at, h.mean(2)], 1))
            f = torch.cat(outs).view(G, K, 768)
            ph = torch.stack([f[:, :third].mean(1), f[:, third:2 * third].mean(1), f[:, 2 * third:].mean(1)], 1)
        feat[sl] = ph.reshape(G, -1).cpu().numpy().astype(np.float16)
        if (g0 // a.games) % 50 == 0:
            done = g0 + G
            print(f"{done}/{len(rows)} games  {done * K / (time.time() - t0):.0f} pos/s", flush=True)
    X = torch.from_numpy(feat.astype(np.float32)).to(dev)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    U, S, Vt = torch.linalg.svd(Z[torch.randperm(len(Z), device=dev)[:30000]], full_matrices=False)
    P = (Z @ Vt[: a.n_pca].T).cpu().numpy().astype(np.float32)
    np.savez(a.out, rows=rows, feat=feat)
    np.savez(a.out.replace(".npz", "_pca.npz"), rows=rows, pca=P)
    print(f"done {len(rows)} games in {time.time() - t0:.0f}s; wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
