"""Rank model on KataGo per-move features (``task2.kgfeat`` output copied to ``data/kg/``).

    python -m task2.kgmodel eval            # train on kg train games, score the validation questions
    python -m task2.kgmodel predict --T 3   # write a submission (needs the test parts)

Per game: summary statistics of the target player's moves (and the opponent's, since matchmaking
pairs similar ranks) by game phase -- main-net log prob of the move, top-1 agreement, score loss
(drop in scoreLead caused by the move) -- and the human-SL log likelihood at each rank profile.
HistGradientBoosting gives p(rank | game); questions aggregate log-probs with temperature T
(``baseline.aggregate``) and pick the expected-score maximiser.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import evalkit as E
from .baseline import OUT_DIR, PROBS_DIR, TEMPS, aggregate, validate

KG_DIR = Path("data/kg")
KG2_DIR = Path("data/kg2")  # extra human-SL profiles (kgfeat --human_only), same chunk names
USE_KG2 = False
POL = ""  # rankpolicy moves.npz (comma-separated for several): append their per-game features (task2.polfeat)
SEQ = Path("data/seq/task2_seq.npz")
SEQ_LOGP = Path("data/runs/r1/logp.npz")
PHASES = ((0, 40), (40, 100), (100, 180))


def load_parts(kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, feat, nt = [], [], []
    # "train" also picks up the later batches (chunk_train2_*)
    for f in sorted(glob.glob(str(KG_DIR / f"chunk_{kind}*_*.npz"))):
        z = np.load(f)
        x = z["feat"].astype(np.float32)
        if USE_KG2:  # append the extra human-SL columns; chunks without them are skipped
            f2 = KG2_DIR / Path(f).name
            if not f2.exists():
                continue
            z2 = np.load(f2)
            assert (z2["rows"] == z["rows"]).all() and z2["feat"].shape[1] == x.shape[1], f2
            x = np.concatenate([x, z2["feat"].astype(np.float32)], -1)
        rows.append(z["rows"]), feat.append(x), nt.append(z["n_turns"])
    return np.concatenate(rows), np.concatenate(feat), np.concatenate(nt)


def game_features(feat: np.ndarray, n_turns: np.ndarray, black: np.ndarray, hd: np.ndarray) -> np.ndarray:
    n, T, C = feat.shape
    t = np.arange(T)
    own = (t[None] % 2 == 0) == black[:, None].astype(bool)
    valid = t[None] < n_turns[:, None]
    # score loss of the move at t (side-to-move perspective): lead before + lead after (opponent's view)
    lead = feat[:, :, 3]
    loss = np.full((n, T), np.nan, np.float32)
    loss[:, :-1] = lead[:, :-1] + lead[:, 1:]
    loss = np.where(valid & np.roll(valid, -1, 1), loss, np.nan)
    wr = feat[:, :, 2]
    wloss = np.full((n, T), np.nan, np.float32)
    wloss[:, :-1] = wr[:, :-1] - (1 - wr[:, 1:])
    lp, top1 = feat[:, :, 0], feat[:, :, 1]
    H = feat[:, :, 4:]
    out = [n_turns, black, hd]
    names = ["n_turns", "black", "hd"]

    def m(x, mask):
        x = np.where(mask, x, np.nan)
        with np.errstate(all="ignore"):
            return np.nanmean(x, 1)

    for side, sm in (("own", own), ("opp", ~own)):
        for a, b in PHASES + ((0, T),):
            ph = valid & sm & (t[None] >= a) & (t[None] < b)
            cl = np.clip(loss, -5, 30)
            for nm, x in (("lp", lp), ("top1", top1), ("loss", cl), ("wloss", np.clip(wloss, -0.5, 1)),
                          ("big2", (loss > 2).astype(np.float32)), ("big5", (loss > 5).astype(np.float32)),
                          ("big10", (loss > 10).astype(np.float32))):
                out.append(m(x, ph & ~np.isnan(loss) if nm != "lp" and nm != "top1" else ph))
                names.append(f"{side}_{nm}_{a}_{b}")
    for a, b in PHASES + ((0, T),):
        ph = (valid & own & (t[None] >= a) & (t[None] < b))[:, :, None]
        with np.errstate(all="ignore"):
            h = np.nanmean(np.where(ph, H, np.nan), 1)
        for k in range(H.shape[2]):
            out.append(h[:, k]), names.append(f"hum{k}_{a}_{b}")
            out.append(h[:, k] - np.nanmean(h, 1)), names.append(f"humrel{k}_{a}_{b}")
    # final position: who leads (resignation / blowouts)
    last = np.clip(n_turns - 1, 0, T - 1)
    out.append(lead[np.arange(n), last] * np.where((last % 2 == 0) == black.astype(bool), 1, -1))
    names.append("final_lead_own")
    return np.stack(out, 1).astype(np.float32), names


def build(kind: str, seq) -> tuple[np.ndarray, np.ndarray]:
    rows, feat, nt = load_parts(kind)
    X, _ = game_features(feat, nt, seq["black"][rows], seq["hd"][rows])
    if POL:
        from .polfeat import features
        X = np.concatenate([X] + [features(p, rows) for p in POL.split(",")], 1)
    return rows, X


def fit(X, y, seed=0):
    clf = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=30, random_state=seed)
    return clf.fit(X, y)


def run_eval():
    seq = np.load(SEQ)
    tr_rows, Xtr = build("train", seq)
    va_rows, Xva = build("val", seq)
    clf = fit(Xtr, seq["label"][tr_rows])
    print(f"HGB: {clf.n_iter_} iters on {len(tr_rows)} games")
    # validation questions restricted to the analysed ones
    # (a game can belong to several questions, so keep questions whose games were all analysed)
    done = pd.Series(np.isin(seq["val_rows"], va_rows)).groupby(seq["val_owner"]).all()
    vq = done.index[done.to_numpy()].to_numpy()
    pos = {r: i for i, r in enumerate(va_rows)}
    keep = np.isin(seq["val_owner"], vq)
    rows_q, owner = seq["val_rows"][keep], seq["val_owner"][keep]
    remap = {q: i for i, q in enumerate(vq)}
    owner = np.array([remap[o] for o in owner])
    logp = np.log(np.clip(clf.predict_proba(Xva[[pos[r] for r in rows_q]]), 1e-6, 1))
    truth, sizes = seq["val_truth"][vq], seq["val_sizes"][vq]
    gtruth = truth[owner]
    print(f"{len(vq)} questions; per-game acc {np.mean(logp.argmax(1) == gtruth):.3f}, "
          f"within1 {np.mean(np.abs(logp.argmax(1) - gtruth) <= 1):.3f}")
    PROBS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(PROBS_DIR / ("kgpol_val.npz" if POL else "kg2_val.npz" if USE_KG2 else "kg_val.npz"), logp=logp.astype(np.float32), owner=owner, truth=truth, sizes=sizes, q=vq)
    for T in TEMPS:
        r = E.report(E.decide(aggregate(logp, owner, len(vq), T)), truth, sizes)
        print(f"T={T:>2}: " + " ".join(f"{k} {v:.3f}" for k, v in r.items()))


def run_predict(T: float, seq_w: float = 0.0, kg_w: float = 1.0, add: tuple = (), name: str = ""):
    """add: (logp.npz path, weight) pairs of other per-game models (rankseq / boardnet layout)."""
    seq = np.load(SEQ)
    X = np.vstack([build(k, seq)[1] for k in ("train", "val")])
    y = np.concatenate([seq["label"][build(k, seq)[0]] for k in ("train", "val")])
    clf = fit(X, y)
    te_rows, Xte = build("test", seq)
    lp_all = kg_w * np.log(np.clip(clf.predict_proba(Xte), 1e-6, 1))
    for path, w in ((SEQ_LOGP, seq_w),) + tuple(add):
        if w > 0:  # add another model's per-game log-probs
            r = np.load(path)
            pos = {x: i for i, x in enumerate(r["test_rows"])}
            lp_all = lp_all + w * r["test_logp"][[pos[x] for x in te_rows]]
    out = []
    for gid, split in ((2, "public"), (3, "private")):
        m = seq["group"][te_rows] == gid
        owner = seq["test_owner"][te_rows[m]]
        qids = list(dict.fromkeys(pd.read_csv(f"data/test/task2/long/queries_{split}.csv").player_id))
        np.savez(PROBS_DIR / f"{'kgpol' if POL else 'kg2' if USE_KG2 else 'kg'}_{split}.npz", logp=lp_all[m].astype(np.float32), owner=owner)
        pred = E.decide(aggregate(lp_all[m], owner, len(qids), T))
        out += [(q, E.RANKS[p]) for q, p in zip(qids, pred)]
    sub = pd.DataFrame(out, columns=["question_id", "pred_rank"])
    validate(sub)
    path = OUT_DIR / (f"task2_{name}.csv" if name else f"task2_{'kg2' if USE_KG2 else 'kg'}_T{T:g}_w{seq_w:g}.csv")
    sub.to_csv(path, index=False)
    print(f"wrote {path}\n{sub.pred_rank.value_counts().reindex(E.RANKS).to_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "predict"])
    ap.add_argument("--T", type=float, default=8)
    ap.add_argument("--seq_w", type=float, default=0.0, help="weight of the sequence model log-probs")
    ap.add_argument("--kg2", action="store_true", help="add the extra human-SL profiles from data/kg2")
    ap.add_argument("--pol", default="", help="rankpolicy moves.npz (comma-separated) whose features are appended")
    ap.add_argument("--kg_w", type=float, default=1.0, help="weight of this model's own log-probs")
    ap.add_argument("--add", nargs="*", default=[], help="other models as path:weight (logp.npz with test_rows)")
    ap.add_argument("--name", default="", help="submission file name (task2_<name>.csv)")
    a = ap.parse_args()
    USE_KG2 = a.kg2
    POL = a.pol
    add = tuple((Path(x.rsplit(":", 1)[0]), float(x.rsplit(":", 1)[1])) for x in a.add)
    run_eval() if a.cmd == "eval" else run_predict(a.T, a.seq_w, a.kg_w, add, a.name)
