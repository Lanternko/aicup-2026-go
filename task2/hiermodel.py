"""Hierarchical Task 2 model: moves -> game -> question, trained end to end.

    python hiermodel.py --out runs/h1   # on the GPU box, next to setmodel.py, set_pol.npz, runs/pf{0,1}/moves.npz

Extends ``setmodel`` (DeepSets over the games of a question): each game's vector also gets a
learned summary of its moves. Per position the input is the cross-fitted rank policy's
log p(played move | rank) for the 10 ranks (minus their mean, plus the mean), whether the target
player made the move, and the turn; a small MLP is mean- and max-pooled over the moves. Training
samples K random positions per game (with replacement), evaluation K evenly spaced ones.
Training games take the moves from the policy that did not see them (pf0 scored fold 1 and
vice versa); validation/test games are run on both policies (with the matching ``*_f0/_f1``
per-game features) and log-probs averaged. Outputs as in ``setmodel``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from setmodel import SIZES, Prep, decide, pack, score  # noqa: E402

D_MOVE = 14


class Moves:
    """Both policies' per-position arrays in RAM; a game is (start, length, black)."""

    def __init__(self, paths):
        self.lp, self.turn, self.index = [], [], []
        base = 0
        for p in paths:
            z = np.load(p)
            off = z["offsets"]
            self.lp.append(z["logp"]), self.turn.append(z["turn"])
            self.index.append({r: (base + off[i], off[i + 1] - off[i], z["black"][i]) for i, r in enumerate(z["rows"])})
            base += off[-1]
            print(f"loaded {p}: {len(z['rows'])} games, {off[-1]} positions", flush=True)
        self.lp, self.turn = np.concatenate(self.lp), np.concatenate(self.turn)

    def games(self, f, rows):
        g = np.array([self.index[f][r] for r in rows], np.int64)
        return g[:, 0], g[:, 1], g[:, 2]

    def gather(self, start, n, black, mask, K, rng=None):
        """start/n/black/mask [B, G] -> move features [B, G, K, D_MOVE] float32."""
        n = np.maximum(n, 1)
        if rng is None:
            u = (np.arange(K) + 0.5) / K
            u = np.broadcast_to(u, start.shape + (K,))
        else:
            u = rng.random(start.shape + (K,))
        idx = start[..., None] + np.minimum((u * n[..., None]).astype(np.int64), n[..., None] - 1)
        idx = np.where(mask[..., None], idx, 0)
        L = self.lp[idx].astype(np.float32)
        t = self.turn[idx].astype(np.int64)
        own = ((t % 2 == 0) == black[..., None].astype(bool)).astype(np.float32)
        mu = L.mean(-1, keepdims=True)
        return np.concatenate([L - mu, mu / 3, own[..., None], (t[..., None] / 200.0).astype(np.float32),
                               (t[..., None] < 40).astype(np.float32)], -1)


class HierNet(nn.Module):
    def __init__(self, d_game, d=128, dm=64, drop=0.3):
        super().__init__()
        self.mv = nn.Sequential(nn.Linear(D_MOVE, dm), nn.GELU(), nn.Linear(dm, dm), nn.GELU(), nn.Linear(dm, dm))
        self.enc = nn.Sequential(nn.Linear(d_game + 2 * dm, d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(drop),
                                 nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 10))

    def forward(self, xm, xg, mask):  # xm [B, G, K, D_MOVE], xg [B, G, d_game], mask [B, G]
        h = self.mv(xm)
        g = torch.cat([xg, h.mean(2), h.amax(2)], -1)
        g = self.enc(g)
        m = mask.unsqueeze(-1).float()
        return self.head((g * m).sum(1) / m.sum(1))


def slots(groups, start, n, black, n_max=20):
    S = np.zeros((len(groups), n_max, 3), np.int64)
    for i, g in enumerate(groups):
        S[i, :len(g), 0], S[i, :len(g), 1], S[i, :len(g), 2] = start[g], n[g], black[g]
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="set_pol.npz")
    ap.add_argument("--seq", default="task2_seq.npz")
    ap.add_argument("--moves", default="runs/pf0/moves.npz,runs/pf1/moves.npz")
    ap.add_argument("--out", default="runs/h1")
    ap.add_argument("--subset", default="kg_val.npz")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--K", type=int, default=96, help="positions per game per training step")
    ap.add_argument("--K_eval", type=int, default=192)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dm", type=int, default=64)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--no_game_feats", action="store_true", help="moves only (zero the per-game features)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    z = np.load(a.data)
    M = Moves(a.moves.split(","))
    prep = Prep(z["tr_X"])
    Xtr = prep(z["tr_X"])
    if a.no_game_feats:
        Xtr[:] = 0
    ytr, key, tr_rows = z["tr_y"].astype(np.int64), z["tr_key"], z["tr_rows"]
    # training game -> the policy that did not train on it
    in0 = np.array([r in M.index[0] for r in tr_rows])
    in1 = np.array([r in M.index[1] for r in tr_rows])
    assert np.all(in0 ^ in1), "each training game must be scored by exactly one policy"
    tr_start, tr_n, tr_black = np.zeros(len(tr_rows), np.int64), np.zeros(len(tr_rows), np.int64), np.zeros(len(tr_rows), np.int64)
    for f, m in ((0, in0), (1, in1)):
        tr_start[m], tr_n[m], tr_black[m] = M.games(f, tr_rows[m])

    order = np.argsort(key, kind="stable")
    starts = np.searchsorted(key[order], np.arange(key.max() + 2))
    cnt = np.diff(starts)
    key_rank = np.zeros(len(cnt), int)
    key_rank[key[order]] = ytr[order]
    by_rank = [np.flatnonzero((key_rank == r) & (cnt >= 5)) for r in range(10)]

    def sample(B):
        groups, y = [], []
        for r in rng.integers(0, 10, B):
            k = by_rank[r][rng.integers(len(by_rank[r]))]
            n = rng.choice(SIZES[SIZES <= cnt[k]])
            groups.append(order[starts[k] + rng.choice(cnt[k], n, replace=False)])
            y.append(r)
        return groups, np.array(y)

    # validation / test inputs per policy f: (per-game feature pack, mask, move slots)
    def inputs(Xf, rows, groups, f):
        xg, mask = pack(prep(Xf), groups)
        if a.no_game_feats:
            xg[:] = 0
        s, n, b = M.games(f, rows)
        return xg, mask, slots(groups, s, n, b)

    vo, vi = z["val_owner"], z["val_idx"]
    vgroups = [vi[vo == q] for q in range(len(z["val_truth"]))]
    vt = z["val_truth"].astype(int)
    # val_X_f* rows are the unique validation games (setdata: np.unique(seq["val_rows"]))
    uval = np.unique(np.load(a.seq)["val_rows"])
    assert len(uval) == len(z["val_X_f0"])
    vin = [inputs(z[f"val_X_f{f}"], uval, vgroups, f) for f in (0, 1)]
    sub = np.load(a.subset)["q"] if a.subset else None

    model = HierNet(Xtr.shape[1], a.d, a.dm, a.drop).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps, pct_start=0.05)
    T = lambda x: torch.from_numpy(x).to(dev)  # noqa: E731

    @torch.no_grad()
    def predict(ins, bs=128):
        model.eval()
        lp = 0
        for xg, mask, S in ins:
            out = []
            for i in range(0, len(xg), bs):
                xm = M.gather(S[i:i + bs, :, 0], S[i:i + bs, :, 1], S[i:i + bs, :, 2], mask[i:i + bs], a.K_eval)
                out.append(F.log_softmax(model(T(xm), T(xg[i:i + bs]), T(mask[i:i + bs])), -1).cpu().numpy())
            lp = lp + np.concatenate(out)
        model.train()
        return lp / len(ins)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log, best = [], -1
    for ep in range(a.epochs):
        t0, tl, ta = time.time(), 0.0, 0.0
        for _ in range(a.steps):
            groups, y = sample(a.batch)
            xg, mask = pack(Xtr, groups)
            S = slots(groups, tr_start, tr_n, tr_black)
            xm = M.gather(S[..., 0], S[..., 1], S[..., 2], mask, a.K, rng)
            logits = model(T(xm), T(xg), T(mask))
            yt = T(y)
            loss = F.cross_entropy(logits, yt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
            ta += (logits.argmax(1) == yt).float().mean().item()
        lp = predict(vin)
        pred = decide(np.exp(lp))
        sc = score(pred, vt)
        rec = {"epoch": ep + 1, "sec": round(time.time() - t0), "loss": round(tl / a.steps, 4),
               "train_acc": round(ta / a.steps, 4), "val_nll": round(float(-lp[np.arange(len(vt)), vt].mean()), 4),
               "val_score": round(float(sc.mean()), 4),
               "by_size": {int(n): round(float(sc[z["val_sizes"] == n].mean()), 3) for n in SIZES}}
        if sub is not None:
            rec["sub_score"] = round(float(sc[sub].mean()), 4)
        print(json.dumps(rec), flush=True)
        log.append(rec)
        if rec["val_score"] > best:
            best = rec["val_score"]
            torch.save(model.state_dict(), out / "best.pt")
            best_val_lp = lp
    (out / "log.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))

    model.load_state_dict(torch.load(out / "best.pt"))
    te_owner, te_group, te_rows = z["te_owner"], z["te_group"], z["te_rows"]
    res = {"val_logp": best_val_lp.astype(np.float32)}
    for gid, name in ((2, "public"), (3, "private")):
        idx = np.flatnonzero(te_group == gid)
        groups = [idx[te_owner[idx] == q] for q in range(te_owner[idx].max() + 1)]
        res[f"{name}_logp"] = predict([inputs(z[f"te_X_f{f}"], te_rows, groups, f) for f in (0, 1)]).astype(np.float32)
    np.savez(out / "pred.npz", **res)
    print(f"done; best val score {best}", flush=True)


if __name__ == "__main__":
    main()
