"""Pack move sequences for the learned Task 1 embedding: ``python -m task1.seqdata``.

Writes ``data/seq/task1_seq.npz`` (copy it to the GPU box; ``task1.embed`` only needs numpy +
torch). Games are black, HD<=1 (the test distribution), so black always moves first and the
token position alone says whose move it is. Tokens: 0..360 = board point (y*19+x), 361 = pass,
362 = padding; sequences are cut at ``SEQ_LEN`` moves.

Arrays:
  moves [N, SEQ_LEN] int16, hd [N] int8, group [N] int8 (0 train player, 1 eval player,
  2 test public candidate, 3 test public query, 4 private candidate, 5 private query),
  label [N] int32 (train-player class id, -1 otherwise), player [N] int32 (any training-file
  player id, -1 for test rows),
  fold{f}_cand / fold{f}_cand_owner / fold{f}_query / fold{f}_query_owner / fold{f}_truth /
  fold{f}_sizes: row indices and owners for the held-out folds (same split as evalkit).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from common.sgf import SIZE, parse_game

from . import evalkit as E

SEQ_LEN = 256
PASS, PAD = SIZE * SIZE, SIZE * SIZE + 1
OUT = Path("data/seq/task1_seq.npz")


def encode(sgf: str) -> tuple[np.ndarray, int]:
    g = parse_game(sgf)
    out = np.full(SEQ_LEN, PAD, np.int16)
    for i, (_, pt) in enumerate(g.moves[:SEQ_LEN]):
        out[i] = PASS if pt is None else pt[1] * SIZE + pt[0]
    return out, g.hd


def encode_all(sgfs) -> tuple[np.ndarray, np.ndarray]:
    enc = [encode(s) for s in sgfs]
    return np.stack([e[0] for e in enc]), np.array([e[1] for e in enc], np.int8)


def main():
    g = E.load_train_black()
    split = E.get_split(g)
    tr = pd.concat([pd.read_csv(f, usecols=["player_id", "game_id", "color", "sgf_content"],
                                dtype={"player_id": str, "game_id": str})
                    for f in sorted(glob.glob("data/train/training/*.csv"))])
    tr = tr[tr.color == "B"].set_index(["player_id", "game_id"]).sgf_content
    sgfs = tr.loc[list(zip(g.meta.player_id, g.meta.game_id))].to_numpy()
    moves, hd = encode_all(sgfs)
    assert (hd <= 1).all()

    is_eval = g.meta.player_id.isin(set(split["eval_players"])).to_numpy()
    group = np.where(is_eval, 1, 0).astype(np.int8)
    codes, inv = np.unique(g.meta.player_id.to_numpy()[~is_eval], return_inverse=True)
    label = np.full(len(g.meta), -1, np.int32)
    label[~is_eval] = inv
    arrays = {}
    key = pd.Series(np.arange(len(g.meta)), index=pd.MultiIndex.from_frame(g.meta[["player_id", "game_id"]]))
    for f, fold in enumerate(split["folds"]):
        cand_ids = list(fold["candidates"])
        arrays[f"fold{f}_cand"] = key.loc[[(p, x) for p in cand_ids for x in fold["candidates"][p]]].to_numpy()
        arrays[f"fold{f}_cand_owner"] = np.repeat(np.arange(len(cand_ids)), E.CAND_GAMES)
        qs = fold["queries"]
        arrays[f"fold{f}_query"] = key.loc[[(q["player_id"], x) for q in qs for x in q["games"]]].to_numpy()
        arrays[f"fold{f}_query_owner"] = np.repeat(np.arange(len(qs)), [q["n"] for q in qs])
        pos = {p: i for i, p in enumerate(cand_ids)}
        arrays[f"fold{f}_truth"] = np.array([pos[q["player_id"]] for q in qs])
        arrays[f"fold{f}_sizes"] = np.array([q["n"] for q in qs])

    parts_m, parts_h, parts_g = [moves], [hd], [group]
    gid = 2
    for split_name in ("public", "private"):
        for kind in ("candidates", "queries"):
            df = pd.read_csv(f"data/test/task1/long/{kind}_{split_name}.csv")
            m, h = encode_all(df.sgf_content)
            parts_m.append(m)
            parts_h.append(h)
            parts_g.append(np.full(len(m), gid, np.int8))
            gid += 1
    n_test = sum(len(m) for m in parts_m[1:])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, moves=np.concatenate(parts_m), hd=np.concatenate(parts_h),
                        group=np.concatenate(parts_g),
                        label=np.concatenate([label, np.full(n_test, -1, np.int32)]),
                        player=np.concatenate([np.unique(g.meta.player_id.to_numpy(), return_inverse=True)[1]
                                               .astype(np.int32), np.full(n_test, -1, np.int32)]),
                        n_classes=np.int32(len(codes)), **arrays)
    print(f"wrote {OUT}: {len(moves)} train-file games ({(~is_eval).sum()} train, {is_eval.sum()} eval), "
          f"{n_test} test games, {len(codes)} classes")


if __name__ == "__main__":
    main()
