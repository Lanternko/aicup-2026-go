"""Question-level set model for Task 2: all games of a question in, one rank distribution out.

    python setmodel.py --data set_pol.npz --out runs/s1 [--epochs 30]   # on the GPU box (numpy + torch)

Per-game rank models summed over a question cannot remove the player-level bias (about half the
per-game error variance on validation is shared within a question), so here a small transformer
looks at the whole question. Training questions are sampled on the fly from (player, colour)
groups of the training games: rank uniform, then a group of that rank, then 5/10/15/20 games
(sizes the group can supply). Input per game: standardised features with NaN -> 0 plus NaN flags.
Validation: the 4000 evalkit questions (and the 813 KataGo-model questions with ``--subset``),
run on both policies' features and log-probs averaged; decision = expected-score argmax.
Writes ``<out>/best.pt``, ``log.json`` and ``pred.npz`` (val_logp [4000,10], test_logp per test
question in test_owner order for groups 2 and 3).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = np.array([5, 10, 15, 20])
ADJ = np.exp(-1)


def decide(P):
    E = P.copy()
    E[:, 1:] += ADJ * P[:, :-1]
    E[:, :-1] += ADJ * P[:, 1:]
    return E.argmax(1)


def score(pred, truth):
    d = np.abs(pred - truth)
    return np.where(d == 0, 1.0, np.where(d == 1, ADJ, 0.0))


class Prep:
    def __init__(self, X):
        X = X.astype(np.float32)
        X[:, 0] = np.log1p(X[:, 0])
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6

    def __call__(self, X):
        X = X.astype(np.float32)
        X[..., 0] = np.log1p(X[..., 0])
        nan = np.isnan(X)
        Z = np.clip(np.nan_to_num((X - self.mu) / self.sd), -6, 6)
        return np.concatenate([Z, nan.astype(np.float32)], -1)


class SetNet(nn.Module):
    def __init__(self, d_in, d=256, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(drop),
                                 nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True,
                                                                   norm_first=True), layers) if layers else None
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 10))

    def forward(self, x, mask):  # x [B, N, d_in], mask [B, N] True = real game
        h = self.enc(x)
        if self.tf is not None:  # layers=0: plain DeepSets mean pooling
            h = self.tf(h, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        return self.head((h * m).sum(1) / m.sum(1))


class SplitNet(nn.Module):
    """Two DeepSets streams (target player's / opponent's features), each pooled on its own,
    then one head on both pooled vectors: the opponents differ game to game, so their stream averages
    towards the player's rank, while the player's own stream carries a bias that does not."""

    def __init__(self, cols, d=128, drop=0.3, pool="mean"):
        super().__init__()
        self.cols = [torch.as_tensor(c) for c in cols]
        self.pool = pool
        self.encs = nn.ModuleList(nn.Sequential(nn.Linear(len(c), d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(drop),
                                                nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d)) for c in cols)
        if pool in ("att", "attmax", "tf1"):
            self.atts = nn.ModuleList(nn.Sequential(nn.Linear(d, max(d // 2, 32)), nn.Tanh(), nn.Linear(max(d // 2, 32), 1))
                                      for _ in cols)
        elif pool == "mha4":
            self.atts = nn.ModuleList(nn.Sequential(nn.Linear(d, max(d // 2, 32)), nn.Tanh(), nn.Linear(max(d // 2, 32), 4))
                                      for _ in cols)
            self.mha_proj = nn.ModuleList(nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.LayerNorm(d)) for _ in cols)
        if pool == "tf1":
            self.tfs = nn.ModuleList(
                nn.TransformerEncoderLayer(d, 4, 2 * d, drop, activation="gelu", batch_first=True, norm_first=True)
                for _ in cols)
        mult = 2 if pool in ("att", "mha4", "tf1") else (3 if pool == "attmax" else 1)
        self.head = nn.Sequential(nn.LayerNorm(d * mult * len(cols)), nn.Dropout(drop),
                                  nn.Linear(d * mult * len(cols), 10))

    def forward(self, x, mask):
        m = mask.unsqueeze(-1).float()
        msum = m.sum(1).clamp(min=1.0)
        pooled = []
        for i, (enc, c) in enumerate(zip(self.encs, self.cols)):
            h = enc(x[..., c.to(x.device)])
            if self.pool == "tf1":
                h = self.tfs[i](h, src_key_padding_mask=~mask)
            mu = (h * m).sum(1) / msum
            if self.pool == "mean":
                pooled.append(mu)
            elif self.pool == "mha4":
                a = self.atts[i](h).masked_fill(~mask.unsqueeze(-1), -1e4)  # [B, N, 4]
                w = torch.softmax(a, 1)  # [B, N, 4]
                ap = torch.einsum("bnk,bnd->bkd", w, h).reshape(h.shape[0], -1)
                pooled.append(torch.cat([mu, self.mha_proj[i](ap)], -1))
            else:
                a = self.atts[i](h).squeeze(-1).masked_fill(~mask, -1e4)
                w = torch.softmax(a, 1).unsqueeze(-1)
                ap = (w * h).sum(1)
                if self.pool in ("att", "tf1"):
                    pooled.append(torch.cat([mu, ap], -1))
                else:
                    mx = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
                    pooled.append(torch.cat([mu, ap, mx], -1))
        return self.head(torch.cat(pooled, -1))


def stream_cols(n_raw, n_pol=1, cols=None):
    """Raw columns: 0-2 base, then per rank policy 80 target-player features and 80 opponent's
    (policy k at 3 + 160k), then appended embeddings (own stream). Prep doubles the columns
    (standardised block, then NaN flags), so each raw column j also maps to n_raw + j."""
    if cols is not None:  # explicit (setdata --extra): appended embeddings go to the own stream
        own, opp = list(cols[0]), list(cols[1])
        n_set = max(max(own), max(opp)) + 1
        own += list(range(n_set, n_raw))
        return [np.array(c + [n_raw + j for j in c]) for c in (own, opp)]
    base = [0, 1, 2]
    own, opp = list(base), list(base)
    for k in range(n_pol):
        own += list(range(3 + 160 * k, 83 + 160 * k))
        opp += list(range(83 + 160 * k, 163 + 160 * k))
    own += list(range(3 + 160 * n_pol, n_raw))
    return [np.array(c + [n_raw + j for j in c]) for c in (own, opp)]


def pack(X, groups, n_max=20):
    out = np.zeros((len(groups), n_max, X.shape[1]), np.float32)
    mask = np.zeros((len(groups), n_max), bool)
    for i, g in enumerate(groups):
        out[i, :len(g)] = X[g]
        mask[i, :len(g)] = True
    return out, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="set_pol.npz")
    ap.add_argument("--out", default="runs/s1")
    ap.add_argument("--subset", default="", help="npz with q (validation question ids) for a second score")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.0, help="Gaussian noise (in sd units) on training inputs")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--emb", default="", help="setemb.py output whose per-game embeddings are appended")
    ap.add_argument("--stream", default="both", choices=["both", "own", "opp", "split"],
                    help="own / opp: only the target player's / opponent's rank-policy features; "
                         "split: separate pooled streams for the two (SplitNet)")
    ap.add_argument("--key_frac", type=float, default=1.0,
                    help="train on this fraction of the (player, colour) groups of each rank (scaling curve)")
    ap.add_argument("--aug", default="", help="valaug.npz: validation games' label/key/player fold, to train on them")
    ap.add_argument("--aug_fold", type=int, default=-1,
                    help="with --aug: add the validation games of players NOT in this fold (0-4) to training; "
                         "only this fold's questions are then clean validation. -1 = all validation players")
    ap.add_argument("--allow_aug_oid", action="store_true", help="allow --aug together with --oid (only safe with --no_val oid)")
    ap.add_argument("--emb_only", action="store_true", help="drop the rank-policy features, keep base + embeddings")
    ap.add_argument("--oid", default="", help="oppfeat.py output: per-game opponent-identification features; "
                                              "with --stream split they are pooled as a stream of their own")
    ap.add_argument("--oid_eval", default="", help="comma list of oppfeat.py files for validation (default: --oid)")
    ap.add_argument("--oid_stream", default="third", choices=["third", "opp", "paired"],
                    help="split: put --oid in own stream, opponent stream, or opp + 3rd joint PairedAnchorStream")
    ap.add_argument("--oid_pool", default="mean", choices=["mean", "att", "attmax", "mha4", "tf1"],
                    help="split: pooling over games per stream (mean, att, attmax, mha4, tf1)")
    ap.add_argument("--loss", default="ce", choices=["ce", "sord", "expscore"],
                    help="training loss: standard CE, SORD ordinal soft-label, or expected-score + CE hybrid")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    z = dict(np.load(a.data))
    n_pol = int(z.pop("n_pol", 1))
    cols = (list(z.pop("own_cols")), list(z.pop("opp_cols"))) if "own_cols" in z else None
    tr_sel = z.pop("tr_sel", None)  # setdata --common: positions of the kept rows in the full training order
    if a.emb:
        e = np.load(a.emb)
        for k, ek in [("tr_X", "tr_E")] + [(f"{s}_X_f{f}", f"{s}_E_f{f}") for s in ("val", "te") for f in (0, 1)]:
            X = z[k][:, :3] if a.emb_only else z[k]
            E_ = e[ek][tr_sel] if (k == "tr_X" and tr_sel is not None) else e[ek]
            z[k] = np.concatenate([X, E_], 1)
    n_oid = 0
    if a.oid:  # appended last, so the columns are the last n_oid raw ones
        # several files (comma list): each training game takes its features from a random one (mixed class-keep
        # rates); validation uses the first --oid_eval file for model selection, the others are scored at the end
        es = [np.load(f) for f in a.oid.split(",")]
        ev_names = a.oid_eval.split(",") if a.oid_eval else a.oid.split(",")
        evs = [np.load(f) for f in ev_names]
        n_oid = es[0]["tr_E"].shape[1]
        trE = es[0]["tr_E"].copy()
        pick = np.random.default_rng(900 + a.seed).integers(len(es), size=len(trE))
        for i in range(1, len(es)):
            trE[pick == i] = es[i]["tr_E"][pick == i]
        val_alt = [(Path(n).stem, [np.concatenate([z[f"val_X_f{f}"], ev[f"val_E_f{f}"].astype(np.float16)], 1)
                                   for f in (0, 1)]) for n, ev in zip(ev_names[1:], evs[1:])]
        e = {"tr_E": trE, **{k: evs[0][k] for k in ("val_E_f0", "val_E_f1", "te_E_f0", "te_E_f1")}}
        for k, ek in [("tr_X", "tr_E")] + [(f"{s}_X_f{f}", f"{s}_E_f{f}") for s in ("val", "te") for f in (0, 1)]:
            E_ = e[ek][tr_sel] if (k == "tr_X" and tr_sel is not None) else e[ek]
            z[k] = np.concatenate([z[k], E_.astype(z[k].dtype)], 1)
    assert not (a.aug and a.oid and not a.allow_aug_oid), "--aug with --oid requires --allow_aug_oid (use --no_val oid only!)"
    aug_eval_mask = None
    if a.aug:  # validation players' games as extra training data (features are out-of-fold already)
        g = np.load(a.aug)
        sel = np.flatnonzero(g["fold"] != a.aug_fold)
        if a.aug_fold >= 0 and "q_fold" in g.files:
            aug_eval_mask = (g["q_fold"] == a.aug_fold)
        pick = np.random.default_rng(500 + a.seed).random(len(sel)) < 0.5  # f0 or f1 view per game
        Xa = np.where(pick[:, None], z["val_X_f0"][sel], z["val_X_f1"][sel])
        z["tr_X"] = np.concatenate([z["tr_X"], Xa.astype(z["tr_X"].dtype)])
        z["tr_y"] = np.concatenate([z["tr_y"], g["y"][sel].astype(z["tr_y"].dtype)])
        z["tr_key"] = np.concatenate([z["tr_key"], g["key"][sel] + z["tr_key"].max() + 1])
        print(f"--aug: +{len(sel)} validation games (held-out player fold {a.aug_fold})", flush=True)
    if a.stream in ("own", "opp"):
        keep = stream_cols(z["tr_X"].shape[1], n_pol, cols)[0 if a.stream == "own" else 1]
        keep = keep[:len(keep) // 2]  # raw columns only (before Prep adds the NaN flags)
        for k in [k for k in z if k.startswith(("tr_X", "val_X", "te_X"))]:
            z[k] = z[k][:, keep]
    prep = Prep(z["tr_X"])
    Xtr = prep(z["tr_X"])
    ytr, key = z["tr_y"].astype(np.int64), z["tr_key"]
    order = np.argsort(key, kind="stable")
    starts = np.searchsorted(key[order], np.arange(key.max() + 2))
    cnt = np.diff(starts)
    key_rank = np.zeros(len(cnt), int)
    key_rank[key[order]] = ytr[order]
    by_rank = [np.flatnonzero((key_rank == r) & (cnt >= 5)) for r in range(10)]
    if a.key_frac < 1:  # training-pool scaling curve: keep a fraction of (player, colour) groups per rank
        krng = np.random.default_rng(1000 + a.seed)
        by_rank = [np.sort(krng.choice(k, max(1, round(a.key_frac * len(k))), replace=False)) for k in by_rank]
    print("keys per rank", [len(k) for k in by_rank], flush=True)

    def sample(B):
        groups, y = [], []
        for r in rng.integers(0, 10, B):
            k = by_rank[r][rng.integers(len(by_rank[r]))]
            n = rng.choice(SIZES[SIZES <= cnt[k]])
            groups.append(order[starts[k] + rng.choice(cnt[k], n, replace=False)])
            y.append(r)
        return groups, np.array(y)

    # validation questions
    vo, vi = z["val_owner"], z["val_idx"]
    vgroups = [vi[vo == q] for q in range(len(z["val_truth"]))]
    vt = z["val_truth"].astype(int)
    vpack = [pack(prep(z[f"val_X_f{f}"]), vgroups) for f in (0, 1)]
    sub = np.load(a.subset)["q"] if a.subset else None

    if a.stream == "split":
        n_raw = z["tr_X"].shape[1]
        streams = stream_cols(n_raw, n_pol, cols)
        if n_oid:  # stream_cols put the appended columns in the own stream: move them
            oid = list(range(n_raw - n_oid, n_raw))
            oid = np.array(oid + [n_raw + j for j in oid])
            streams[0] = streams[0][~np.isin(streams[0], oid)]
            if a.oid_stream == "opp":
                streams[1] = np.concatenate([streams[1], oid])
            elif a.oid_stream == "paired":
                streams[1] = np.concatenate([streams[1], oid])
                streams.append(np.arange(2 * n_raw))  # Stream 2: joint [own, opp, winlead, oid] BEFORE attention!
            else:
                streams.append(oid)
            print("stream widths", [len(c) for c in streams], flush=True)
        model = SplitNet(streams, a.d, a.drop, pool=a.oid_pool).to(dev)
    else:
        model = SetNet(Xtr.shape[1], a.d, a.layers, drop=a.drop).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * a.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05)

    @torch.no_grad()
    def predict(packs):
        model.eval()
        lp = 0
        for x, m in packs:
            out = []
            for i in range(0, len(x), 1024):
                out.append(F.log_softmax(model(torch.from_numpy(x[i:i + 1024]).to(dev),
                                               torch.from_numpy(m[i:i + 1024]).to(dev)), -1).cpu().numpy())
            lp = lp + np.concatenate(out)
        model.train()
        return lp / len(packs)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log, best = [], -1
    for ep in range(a.epochs):
        t0, tl, ta = time.time(), 0.0, 0.0
        for _ in range(a.steps):
            groups, y = sample(a.batch)
            x, m = pack(Xtr, groups)
            if a.noise:
                h = x.shape[-1] // 2  # standardised block (the rest are NaN flags)
                x[..., :h] += a.noise * rng.standard_normal(x[..., :h].shape, np.float32)
            logits = model(torch.from_numpy(x).to(dev), torch.from_numpy(m).to(dev))
            yt = torch.from_numpy(y).to(dev)
            if a.loss == "ce":
                loss = F.cross_entropy(logits, yt)
            elif a.loss == "sord":
                # Ordinal soft targets: q(k|y) proportional to exp(-|k - y| * 1.5)
                ks = torch.arange(10, device=dev, dtype=torch.float32)[None]
                q = torch.softmax(-1.5 * (ks - yt[:, None].float()).abs(), dim=-1)
                loss = -(q * F.log_softmax(logits, dim=-1)).sum(-1).mean()
            else:  # expscore: 0.5 * CE + 0.5 * (-expected competition score)
                p = F.softmax(logits, dim=-1)
                ks = torch.arange(10, device=dev)[None]
                dist = (ks - yt[:, None]).abs()
                w_sc = torch.where(dist == 0, 1.0, torch.where(dist == 1, ADJ, 0.0))
                loss = 0.5 * F.cross_entropy(logits, yt) + 0.5 * (1.0 - (p * w_sc).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
            ta += (logits.argmax(1) == yt).float().mean().item()
        lp = predict(vpack)
        pred = decide(np.exp(lp))
        sc = score(pred, vt)
        rec = {"epoch": ep + 1, "sec": round(time.time() - t0), "loss": round(tl / a.steps, 4),
               "train_acc": round(ta / a.steps, 4), "val_nll": round(float(-lp[np.arange(len(vt)), vt].mean()), 4),
               "val_score": round(float(sc.mean()), 4), "val_exact": round(float((pred == vt).mean()), 4),
               "by_size": {int(n): round(float(sc[z["val_sizes"] == n].mean()), 3) for n in SIZES}}
        if sub is not None:
            rec["sub_score"] = round(float(sc[sub].mean()), 4)
        sel_sc = float(sc[aug_eval_mask].mean()) if aug_eval_mask is not None else rec["val_score"]
        if aug_eval_mask is not None:
            rec["oof_score"] = round(sel_sc, 4)
        print(json.dumps(rec), flush=True)
        log.append(rec)
        if sel_sc > best:
            best = sel_sc
            torch.save(model.state_dict(), out / "best.pt")
            best_val_lp = lp
    (out / "log.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))

    model.load_state_dict(torch.load(out / "best.pt"))
    te_owner, te_group = z["te_owner"], z["te_group"]
    res = {"val_logp": best_val_lp.astype(np.float32)}
    if a.oid:
        for name, Xs in val_alt:
            res[f"val_logp_{name}"] = predict([pack(prep(X), vgroups) for X in Xs]).astype(np.float32)
    for gid, name in ((2, "public"), (3, "private")):
        idx = np.flatnonzero(te_group == gid)
        groups = [idx[te_owner[idx] == q] for q in range(te_owner[idx].max() + 1)]
        res[f"{name}_logp"] = predict([pack(prep(z[f"te_X_f{f}"]), groups) for f in (0, 1)]).astype(np.float32)
    np.savez(out / "pred.npz", **res)
    print(f"done; best val score {best}", flush=True)


if __name__ == "__main__":
    main()
