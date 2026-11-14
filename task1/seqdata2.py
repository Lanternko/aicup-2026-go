"""Pack move sequences for the learned embedding on the *added* test format: ``python -m task1.seqdata2``.

Writes ``data/seq/task1v2_seq.npz`` for ``task1/embed.py`` (copy to the GPU box). Rows: every HD<=1
training game (both colours, ``task1.eval2.load_train`` order) followed by the added-test
candidates/queries. Tokens: 0..360 board point, 361 pass, 362 padding; ``own`` = 0 if the row's
player is black, 1 if white (the model needs it now that both colours occur).

Arrays: moves [N, SEQ_LEN] int16, hd int8, own int8, group int8 (0 half-A train player,
1 eval2 player, 2 half-B player, 3 pub2 candidate, 4 pub2 query, 5 priv2 candidate, 6 priv2
query), label int32 (half-A class id, else -1), player int32, n_classes, and the eval2 folds as
fold{f}_{cand,cand_owner,query,query_owner,truth,sizes}.
"""
from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import eval2 as V
from . import evalkit as E
from .verify2 import halves

SEQ_LEN = 256
PASS, PAD = 361, 362
OUT = Path("data/seq/task1v2_seq.npz")
_MOVE = re.compile(r";[BW]\[([a-s]{0,2})\]")


def encode(sgfs) -> np.ndarray:
    out = np.full((len(sgfs), SEQ_LEN), PAD, np.int16)
    for r, s in enumerate(sgfs):
        for i, m in enumerate(_MOVE.finditer(s)):
            if i >= SEQ_LEN:
                break
            p = m.group(1)
            out[r, i] = PASS if len(p) < 2 else (ord(p[1]) - 97) * 19 + (ord(p[0]) - 97)
    return out


def main():
    g = V.load_train()
    split = V.get_split(g)
    half_a, half_b, _ = halves(g, split)
    sgfs = []
    for stem in sorted(Path(p).with_suffix("") for p in glob.glob(str(E.FEAT_DIR / "train_*.parquet"))):
        hd = pd.read_parquet(stem.with_suffix(".parquet"), columns=["hd"]).hd.to_numpy()
        csv = pd.read_csv(f"data/train/training/{stem.name}.csv", usecols=["sgf_content"]).sgf_content.to_numpy()
        sgfs.append(csv[hd <= 1])
    sgfs = np.concatenate(sgfs)
    assert len(sgfs) == len(g.meta)
    moves = encode(sgfs)
    pid = g.meta.player_id.to_numpy()
    group = np.full(len(pid), 2, np.int8)
    group[np.isin(pid, list(half_a))] = 0
    group[np.isin(pid, split["eval_players"])] = 1
    codes, inv = np.unique(pid[group == 0], return_inverse=True)
    label = np.full(len(pid), -1, np.int32)
    label[group == 0] = inv
    arrays = {}
    key = pd.Series(np.arange(len(g.meta)), index=pd.MultiIndex.from_frame(g.meta[["player_id", "game_id"]]))
    for f, fold in enumerate(split["folds"]):
        cand_ids = list(fold["candidates"])
        arrays[f"fold{f}_cand"] = key.loc[[(p, x) for p in cand_ids for x in fold["candidates"][p]]].to_numpy()
        arrays[f"fold{f}_cand_owner"] = np.repeat(np.arange(len(cand_ids)), [len(fold["candidates"][p]) for p in cand_ids])
        qs = fold["queries"]
        arrays[f"fold{f}_query"] = key.loc[[(q["player_id"], x) for q in qs for x in q["games"]]].to_numpy()
        arrays[f"fold{f}_query_owner"] = np.repeat(np.arange(len(qs)), [q["n"] for q in qs])
        pos = {p: i for i, p in enumerate(cand_ids)}
        arrays[f"fold{f}_truth"] = np.array([pos[q["player_id"]] for q in qs])
        arrays[f"fold{f}_sizes"] = np.array([q["n"] for q in qs])
    parts = {"moves": [moves], "hd": [g.meta.hd.to_numpy().astype(np.int8)],
             "own": [(g.meta.color.to_numpy() == "W").astype(np.int8)], "group": [group]}
    gid = 3
    for sp in ("public", "private"):
        for kind in ("candidates2", "queries2"):
            df = pd.read_csv(f"data/test/task1/long/{kind}_{sp}.csv")
            hd = df.sgf_content.str.extract(r"HD\[(\d+)\]")[0].fillna(0).astype(int).to_numpy()
            parts["moves"].append(encode(df.sgf_content.to_numpy()))
            parts["hd"].append(hd.astype(np.int8))
            parts["own"].append((df.color.to_numpy() == "W").astype(np.int8))
            parts["group"].append(np.full(len(df), gid, np.int8))
            gid += 1
    n_test = sum(len(m) for m in parts["moves"][1:])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **{k: np.concatenate(v) for k, v in parts.items()},
                        label=np.concatenate([label, np.full(n_test, -1, np.int32)]),
                        player=np.concatenate([np.unique(pid, return_inverse=True)[1].astype(np.int32),
                                               np.full(n_test, -1, np.int32)]),
                        n_classes=np.int32(len(codes)), **arrays)
    print(f"wrote {OUT}: {len(moves)} train-file games (A {np.sum(group == 0)}, eval {np.sum(group == 1)}, "
          f"B {np.sum(group == 2)}), {n_test} test games, {len(codes)} classes")


if __name__ == "__main__":
    main()
