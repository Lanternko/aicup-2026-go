"""Pack move sequences for the Task 2 rank model: ``python -m task2.seqdata``.

Writes ``data/seq/task2_seq.npz`` (copy to the GPU box; ``task2.rankseq`` needs numpy + torch).
All HD<=1 training games of both colours, in ``evalkit.load_train`` order, then the test query
games (public, private) in long-CSV order. Tokens as in ``task1.seqdata`` (0..360 point, 361
pass, 362 pad), cut at ``SEQ_LEN`` moves; ``black`` says which side the target player is.

Arrays: moves [N, SEQ_LEN] int16, hd/black/group [N] int8 (group 0 train player, 1 validation
player, 2 public test, 3 private test), label [N] int8 (rank index, -1 for test),
val_rows / val_owner / val_truth / val_sizes (validation questions, same as evalkit),
test_owner (question index within its split for group 2/3 rows).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from task1 import seqdata as S1

from . import evalkit as E

SEQ_LEN = 384
OUT = Path("data/seq/task2_seq.npz")
S1.SEQ_LEN = SEQ_LEN  # encode() reads the module constant


def main():
    g = E.load_train()
    split = E.get_split(g)
    tr = pd.concat([pd.read_csv(f, usecols=["player_id", "game_id", "sgf_content"],
                                dtype={"player_id": str, "game_id": str})
                    for f in sorted(glob.glob("data/train/training/*.csv"))])
    tr = tr.set_index(["player_id", "game_id"]).sgf_content
    sgfs = tr.loc[list(zip(g.meta.player_id, g.meta.game_id))].to_numpy()
    del tr
    moves, hd = S1.encode_all(sgfs)
    assert (hd <= 1).all()
    is_val = g.meta.player_id.isin(set(split["val_players"])).to_numpy()
    qs = split["questions"]
    rows, owner = E.question_rows(g, qs)

    parts = {"moves": [moves], "hd": [hd], "black": [(g.meta.color == "B").to_numpy().astype(np.int8)],
             "group": [is_val.astype(np.int8)],
             "label": [g.meta["rank"].map(E.RANK_IDX).to_numpy().astype(np.int8)], "test_owner": [np.full(len(hd), -1)]}
    for gid, name in ((2, "public"), (3, "private")):
        df = pd.read_csv(f"data/test/task2/long/queries_{name}.csv")
        m, h = S1.encode_all(df.sgf_content)
        _, inv = np.unique(df.player_id.to_numpy(), return_inverse=True)
        first = list(dict.fromkeys(df.player_id))
        pos = {q: i for i, q in enumerate(first)}
        for k, v in (("moves", m), ("hd", h), ("black", (df.color == "B").to_numpy().astype(np.int8)),
                     ("group", np.full(len(m), gid, np.int8)), ("label", np.full(len(m), -1, np.int8)),
                     ("test_owner", df.player_id.map(pos).to_numpy())):
            parts[k].append(v)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **{k: np.concatenate(v) for k, v in parts.items()},
                        val_rows=rows, val_owner=owner,
                        val_truth=np.array([E.RANK_IDX[q["rank"]] for q in qs]),
                        val_sizes=np.array([q["n"] for q in qs]))
    print(f"wrote {OUT}: {len(hd)} train-file games ({(~is_val).sum()} train, {is_val.sum()} val), "
          f"{len(qs)} val questions")


if __name__ == "__main__":
    main()
