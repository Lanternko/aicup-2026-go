"""First N moves of every game as point indices, aligned row-for-row with ``common.build_features``.

    python -m common.moveseq <csv> <out_dir>      # writes <out_dir>/<stem>_seq.npz

seq int16 [N, NMOV]: y*19+x of move i (361 = pass, -1 = no move); col int8 [N, NMOV]: 1=B, 2=W
as written in the SGF; own int8 [N]: 1 if the row's player is black else 2 (HD<=1 only: for HD>=2
the SGF labels are inverted and the handicap stones are missing, so callers should ignore them).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

NMOV = 60
_MOVE = re.compile(r";([BW])\[([a-s]{0,2})\]")


def parse(sgf: str):
    seq = np.full(NMOV, -1, np.int16)
    col = np.zeros(NMOV, np.int8)
    for i, m in enumerate(_MOVE.finditer(sgf)):
        if i >= NMOV:
            break
        c, p = m.group(1), m.group(2)
        col[i] = 1 if c == "B" else 2
        seq[i] = 361 if len(p) < 2 else (ord(p[1]) - 97) * 19 + (ord(p[0]) - 97)
    return seq, col


def build(csv: Path, out_dir: Path):
    df = pd.read_csv(csv, usecols=["sgf_content", "color"])
    out = [parse(s) for s in df.sgf_content.values]
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{csv.stem}_seq.npz", seq=np.stack([o[0] for o in out]),
                        col=np.stack([o[1] for o in out]),
                        own=np.where(df.color.values == "B", 1, 2).astype(np.int8))
    return len(df)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path, nargs="+")
    ap.add_argument("--out_dir", type=Path, required=True)
    a = ap.parse_args()
    for c in a.csv:
        print(c.name, build(c, a.out_dir), flush=True)
