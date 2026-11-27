"""Which server do the competition games look like? humanv0 zero-shot move NLL under each metadata source
(rank unknown), then with source FOX and both players' rank swept over 9d..15k (GPU box, minutes).

    python srctest.py --data task2_seq.npz --games 3000 --K 16

Lower NLL = the metadata the games resemble most. The rank sweep also maps each competition label to the
Fox rank whose metadata fits it best (scale alignment for any external Fox data).
"""
import argparse
import datetime
import sys

import numpy as np
import torch
import torch.nn.functional as F

from kgft import PAD, kg_build, kg_inputs, load_kg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="task2_seq.npz")
    ap.add_argument("--ckpt", default="../kgft/b18c384nbt-humanv0.ckpt")
    ap.add_argument("--kgpy", default="../kgft/kg/python")
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--sweep_sources", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    sys.path.insert(0, a.kgpy)
    from sgfmetadata import SGFMetadata

    d = np.load(a.data)
    moves, black, group, label = d["moves"], d["black"], d["group"], d["label"]
    tr = np.flatnonzero(group == 0)
    rows = np.sort(np.random.default_rng(0).choice(tr, a.games, replace=False))
    board, mv, prev, ko, tn = kg_build(moves[rows], black[rows], a.K, seed=0, side="all")
    lab = np.repeat(label[rows], a.K)
    flat = [torch.from_numpy(np.ascontiguousarray(x.reshape(-1, *x.shape[2:]))).to(dev) for x in (board, mv, prev, ko, tn)]
    ok = (flat[1] < 361).cpu().numpy()  # skip passes / padding
    m = load_kg(a.ckpt, a.kgpy, "cpu").to(dev).eval()

    def run(md):
        mr = torch.tensor(np.stack([md.get_metadata_row(p, 361) for p in ("b", "w")]), dtype=torch.float32, device=dev)
        out = []
        with torch.no_grad():
            for i in range(0, len(flat[1]), a.bs):
                b, v, p, k, t = (x[i:i + a.bs] for x in flat)
                sp, gl, me = kg_inputs(b, p, k, t, mr)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = m.conv_spatial(sp.float()) + m.linear_global(gl)[..., None, None] + m.metadata_encoder(me, None)[..., None, None]
                    mask = sp[:, 0:1].float()
                    msh, ms = mask.sum((2, 3), keepdim=True), mask.sum()
                    for blk in m.blocks:
                        o = blk(o, mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)
                    o = m.act_trunkfinal(m.norm_trunkfinal(o, mask=mask, mask_sum=ms))
                    lg = m.policy_head(o, mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)[:, 0]
                lp = F.log_softmax(lg.float(), -1).gather(1, v.long().clamp(max=361)[:, None])[:, 0]
                out.append(-lp.cpu().numpy())
        nll = np.concatenate(out)
        return nll[ok].mean(), np.array([nll[ok & (lab == r)].mean() for r in range(10)])

    base = dict(bIsHuman=True, wIsHuman=True, gameDate=datetime.date(2020, 1, 1))
    names = {0: "unknown", 1: "OGS", 2: "KGS", 3: "FOX", 4: "TYGEM", 5: "GOGOD", 6: "GO4GO"}
    print(f"{ok.sum()} positions from {a.games} training games; NLL by competition label 0..9 (D..6D)", flush=True)
    print("== source, rank unknown")
    for s, n in names.items():
        tot, by = run(SGFMetadata(bRankIsUnknown=True, wRankIsUnknown=True, source=s, **base))
        print(f"{n:8s} {tot:.4f}  " + " ".join(f"{x:.3f}" for x in by), flush=True)
    if a.sweep_sources:  # rank known: each source at its best rank (rank-unknown rows are a poor prior)
        print("== each source with both players at inverse rank r, r = 3..13; min over r per label")
        for s, n in names.items():
            B = np.stack([run(SGFMetadata(inverseBRank=r, inverseWRank=r, source=s, **base))[1] for r in range(3, 14)])
            print(f"{n:8s} mean of per-label min {B.min(0).mean():.4f}  " + " ".join(f"{x:.3f}" for x in B.min(0))
                  + "  best inv r " + " ".join(str(3 + i) for i in B.argmin(0)), flush=True)
        return
    print("== source FOX, both players at inverse rank r (1=9d, 9=1d, 10=1k, ...)")
    res = {}
    for r in list(range(1, 25)):
        tot, by = run(SGFMetadata(inverseBRank=r, inverseWRank=r, source=SGFMetadata.SOURCE_FOX, **base))
        res[r] = by
        nm = f"{10 - r}d" if r <= 9 else f"{r - 9}k"
        print(f"inv {r:2d} {nm:4s} {tot:.4f}  " + " ".join(f"{x:.3f}" for x in by), flush=True)
    R = np.array(list(res)); B = np.stack(list(res.values()))
    best = R[B.argmin(0)]
    print("best Fox rank per competition label:", " ".join(f"{10 - r}d" if r <= 9 else f"{r - 9}k" for r in best))


if __name__ == "__main__":
    main()
