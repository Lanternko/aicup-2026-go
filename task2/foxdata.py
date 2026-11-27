"""Fox games (featurecat/go-dataset, GPL-3.0) -> extra kgft training rows for the E-123 pilot.

    # 1. per rank archive, with the venv that has py7zr (downloads are untrusted: -I, script elsewhere)
    ~/venvs/fox7z/bin/python -I foxdata.py parse --archive ~/data/fox_raw/1k2.7z.001 \
        --work ~/data/fox_raw/x/1k --out ~/data/fox_parsed/fox_1k.npz
    # 2. dedup against every competition game, sample, append to a copy of task2_seq
    python -I foxdata.py build --seq task2_seq.npz --parts ~/data/fox_parsed/fox_*.npz --per_rank 40000 \
        --out task2_seq_fox.npz

``parse`` extracts the (multi-volume) archive into ``--work``, keeps 19x19 games with no handicap and no setup
stones whose two players have the same Fox rank (BR == WR, one of FOX_RANKS) and at least ``--min_moves``
moves, encodes them like ``task1.seqdata`` (y * 19 + x, pass 361, PAD 362, 384 tokens) and deletes ``--work``.

``build`` drops every Fox game whose first ``--hash_len`` moves equal those of a competition game (train,
validation or test) under any of the 8 board symmetries, and Fox duplicates, then samples ``--per_rank``
games per Fox rank and appends them with group 0, label 10 + Fox rank (kgft ``--fox_heads`` trains them on
their own heads, never on the competition heads), hd 0, test_owner -1 and a random target colour (both
players have the same rank, so own and opponent moves go to the same head). Competition rows keep their
indices, so the fold files (``fold*_rows.npy``) and val_rows stay valid.
"""
from __future__ import annotations

import argparse
import glob
import re
import shutil
from pathlib import Path

import numpy as np

SEQ_LEN, PASS, PAD = 384, 361, 362
FOX_RANKS = ["2级", "1级", "1段", "2段", "3段", "4段", "5段"]  # 2k 1k 1d 2d 3d 4d 5d -> 0..6
MOVE = re.compile(r";\s*([BW])\[([a-t]{0,2})\]")


def prop(head: str, key: str):
    m = re.search(r"(?<![A-Z])" + key + r"\[([^\]]*)\]", head)
    return m.group(1).strip() if m else None


def parse_sgf(text: str, min_moves: int):
    first = text.find(";", text.find(";") + 1)  # header = the root node
    head = text[:first if first > 0 else len(text)]
    if "AB[" in head or "AW[" in head or (prop(head, "SZ") or "19") != "19":
        return None
    ha = prop(head, "HA")
    if ha not in (None, "", "0"):
        return None
    br, wr = prop(head, "BR"), prop(head, "WR")
    if br != wr or br not in FOX_RANKS:
        return None
    mv = MOVE.findall(text[first:] if first > 0 else "")
    if len(mv) < min_moves or mv[0][0] != "B":
        return None
    out = np.full(SEQ_LEN, PAD, np.int16)
    prev = None
    for i, (c, p) in enumerate(mv[:SEQ_LEN]):
        if c == prev:  # not alternating (extra/handicap-like moves): skip the game
            return None
        prev = c
        if p in ("", "tt"):
            out[i] = PASS
        elif len(p) == 2 and p[0] <= "s" and p[1] <= "s":
            out[i] = (ord(p[1]) - 97) * 19 + (ord(p[0]) - 97)
        else:
            return None
    dt = prop(head, "DT") or ""
    year = int(dt[:4]) if dt[:4].isdigit() else 0
    return out, FOX_RANKS.index(br), year


def parse(a):
    work = Path(a.work)
    if a.archive:
        import multivolumefile
        import py7zr
        work.mkdir(parents=True, exist_ok=False)  # always a new, empty directory
        base = a.archive[:-4] if a.archive.endswith(".001") else a.archive
        with multivolumefile.open(base, mode="rb") as vol, py7zr.SevenZipFile(vol, "r") as z:
            z.extractall(path=work)
        print(f"extracted {a.archive} -> {work}", flush=True)
    files = sorted(p for p in work.rglob("*.sgf") if p.is_file() and not p.is_symlink())
    moves, rank, year, n_bad = [], [], [], 0
    for i, f in enumerate(files):
        raw = f.read_bytes()[:200000]
        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError:
            txt = raw.decode("gb18030", errors="replace")
        r = parse_sgf(txt, a.min_moves)
        if r is None:
            n_bad += 1
            continue
        moves.append(r[0])
        rank.append(r[1])
        year.append(r[2])
        if i % 100000 == 0:
            print(f"  {i}/{len(files)} files", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rank = np.array(rank, np.int8)
    np.savez(a.out + ".tmp.npz", moves=np.stack(moves), rank=rank, year=np.array(year, np.int16))
    Path(a.out + ".tmp.npz").replace(a.out)
    print(f"wrote {a.out}: {len(moves)} games kept, {n_bad} dropped of {len(files)}; "
          f"ranks {np.bincount(rank, minlength=len(FOX_RANKS)).tolist()}; "
          f"years {np.unique(year, return_counts=True)}", flush=True)
    if a.archive and not a.keep:
        shutil.rmtree(work)
        print(f"removed {work}", flush=True)


def sym_maps():
    """[8, 363] point maps for the 8 board symmetries (pass and PAD fixed)."""
    y, x = np.divmod(np.arange(361), 19)
    out = []
    for t in range(8):
        yy, xx = (x, y) if t & 4 else (y, x)
        if t & 1:
            yy = 18 - yy
        if t & 2:
            xx = 18 - xx
        out.append(np.concatenate([yy * 19 + xx, [PASS, PAD]]))
    return np.stack(out).astype(np.int64)


def canon_hash(moves, L):
    """Symmetry-invariant 64-bit hash of each game's first L tokens (min over the 8 symmetries)."""
    w = (np.uint64(1000003) ** np.arange(L, dtype=np.uint64)).astype(np.uint64)
    maps = sym_maps()
    best = np.full(len(moves), np.iinfo(np.uint64).max, np.uint64)
    for i in range(0, len(moves), 200000):
        m = moves[i:i + 200000, :L].astype(np.int64)
        for s in maps:
            h = ((s[m] + 1).astype(np.uint64) * w).sum(1, dtype=np.uint64)
            best[i:i + len(m)] = np.minimum(best[i:i + len(m)], h)
    return best


def build(a):
    d = dict(np.load(a.seq))
    n0 = len(d["moves"])
    comp = set(canon_hash(d["moves"], a.hash_len).tolist())
    parts = [np.load(p) for p in sorted(sum((glob.glob(p) for p in a.parts), []))]
    fm = np.concatenate([p["moves"] for p in parts])
    fr = np.concatenate([p["rank"] for p in parts]).astype(np.int64)
    fh = canon_hash(fm, a.hash_len)
    in_comp = np.array([h in comp for h in fh.tolist()])
    _, first = np.unique(fh, return_index=True)
    uniq = np.zeros(len(fh), bool)
    uniq[first] = True
    keep = uniq & ~in_comp
    print(f"{len(fm)} Fox games: {in_comp.sum()} match a competition game, {(~uniq).sum()} Fox duplicates; "
          f"{keep.sum()} left, by rank {np.bincount(fr[keep], minlength=len(FOX_RANKS)).tolist()}", flush=True)
    rng = np.random.default_rng(a.seed)
    sel = np.concatenate([rng.permutation(np.flatnonzero(keep & (fr == k)))[:a.per_rank]
                          for k in range(len(FOX_RANKS))])
    sel.sort()
    n = len(sel)
    add = {"moves": fm[sel], "hd": np.zeros(n, d["hd"].dtype), "black": rng.integers(0, 2, n).astype(d["black"].dtype),
           "group": np.zeros(n, d["group"].dtype), "label": (10 + fr[sel]).astype(d["label"].dtype),
           "test_owner": np.full(n, -1, d["test_owner"].dtype)}
    for k, v in add.items():
        assert d[k].shape[1:] == v.shape[1:], k
        d[k] = np.concatenate([d[k], v])
    d["fox_src_rank"] = np.concatenate([np.full(n0, -1, np.int8), fr[sel].astype(np.int8)])
    np.savez(a.out + ".tmp.npz", **d)
    Path(a.out + ".tmp.npz").replace(a.out)
    print(f"wrote {a.out}: {n0} competition rows + {n} Fox rows "
          f"({np.bincount(fr[sel], minlength=len(FOX_RANKS)).tolist()})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["parse", "build"])
    ap.add_argument("--archive", default="", help="parse: first volume (.7z.001); empty = --work already extracted")
    ap.add_argument("--work", default="")
    ap.add_argument("--keep", action="store_true", help="parse: keep the extracted files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_moves", type=int, default=50)
    ap.add_argument("--seq", default="task2_seq.npz")
    ap.add_argument("--parts", nargs="+", default=[])
    ap.add_argument("--per_rank", type=int, default=40000)
    ap.add_argument("--hash_len", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    parse(a) if a.cmd == "parse" else build(a)


if __name__ == "__main__":
    main()
