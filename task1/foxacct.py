"""Fox account games (featurecat/go-dataset, GPL-3.0) as extra player classes for Task 1 (E-136, CPU part).

E-131: 50% -> 100% of the training classes gave g = +0.025 on H1 (embedding only), so we add Fox accounts with
many games as extra training classes. Only as training classes: Fox games are never matched against test games.

    # 1. per rank archive (downloads are untrusted: -I, script outside the data dir, fresh work dir)
    ~/venvs/fox7z/bin/python -I foxacct.py scan --archive ~/data/fox_raw/1k2.7z.001 \
        --work ~/data/fox_acct/x_1k --out ~/data/fox_acct/scan_1k.npz
    # 2. symmetry-invariant hashes of every competition game (task 1 and task 2 sequence files)
    python -I foxacct.py hash --seq task1v2_seq.npz task2_seq.npz --out comp_hash.npy
    # 3. drop competition matches and Fox duplicates, keep accounts with >= --min_games, one row per (game, side)
    python -I foxacct.py select --parts ~/data/fox_acct/scan_*.npz --comp comp_hash.npy --out fox_t1rows.npz
    # 4. append to a copy of task1v2_seq.npz as group 7 (labels after the competition classes)
    python -I foxacct.py merge --seq task1v2_seq.npz --fox fox_t1rows.npz --out task1v2_seq_fox.npz

``scan`` keeps 19x19 games without handicap or setup stones with >= --min_moves alternating moves (black first)
and records both account names (PB / PW), Fox ranks (BR / WR, any value) and the year. Moves are encoded like
``task1.seqdata2`` (y * 19 + x, pass 361, PAD 362, 256 tokens). The extracted files are deleted afterwards.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import shutil
from pathlib import Path

import numpy as np

SEQ_LEN, PASS, PAD = 256, 361, 362
MOVE = re.compile(r";\s*([BW])\[([a-t]{0,2})\]")
FOX_GROUP = 7


def prop(head: str, key: str):
    m = re.search(r"(?<![A-Z])" + key + r"\[([^\]]*)\]", head)
    return m.group(1).strip() if m else None


def parse_sgf(text: str, min_moves: int):
    first = text.find(";", text.find(";") + 1)  # header = the root node
    head = text[:first if first > 0 else len(text)]
    if "AB[" in head or "AW[" in head or (prop(head, "SZ") or "19") != "19":
        return None
    if prop(head, "HA") not in (None, "", "0"):
        return None
    pb, pw = prop(head, "PB"), prop(head, "PW")
    if not pb or not pw or pb == pw:
        return None
    mv = MOVE.findall(text[first:] if first > 0 else "")
    if len(mv) < min_moves or mv[0][0] != "B":
        return None
    out = np.full(SEQ_LEN, PAD, np.int16)
    prev = None
    for i, (c, p) in enumerate(mv):
        if c == prev:
            return None
        prev = c
        if i >= SEQ_LEN:
            continue
        if p in ("", "tt"):
            out[i] = PASS
        elif len(p) == 2 and p[0] <= "s" and p[1] <= "s":
            out[i] = (ord(p[1]) - 97) * 19 + (ord(p[0]) - 97)
        else:
            return None
    dt = prop(head, "DT") or ""
    return out, pb, pw, prop(head, "BR") or "", prop(head, "WR") or "", int(dt[:4]) if dt[:4].isdigit() else 0


def decode(raw: bytes) -> str:
    """UTF-8; about half the files have names whose last byte of a CJK character became '?' (lossy conversion
    upstream). backslashreplace keeps the exact bytes, so an account's (corrupted) name stays one stable key."""
    return raw.decode("utf-8", errors="backslashreplace")


def scan(a):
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
    rows, n_bad = [], 0
    for i, f in enumerate(files):
        r = parse_sgf(decode(f.read_bytes()[:200000]), a.min_moves)
        if r is None:
            n_bad += 1
        else:
            rows.append(r)
        if i % 100000 == 0:
            print(f"  {i}/{len(files)} files", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cols = list(zip(*rows))
    np.savez(a.out + ".tmp.npz", moves=np.stack(cols[0]), pb=np.array(cols[1]), pw=np.array(cols[2]),
             br=np.array(cols[3]), wr=np.array(cols[4]), year=np.array(cols[5], np.int16))
    Path(a.out + ".tmp.npz").replace(a.out)
    names = np.concatenate([cols[1], cols[2]])
    _, cnt = np.unique(names, return_counts=True)
    print(f"wrote {a.out}: {len(rows)} games kept, {n_bad} dropped of {len(files)}; {len(cnt)} accounts, "
          f">=30 games: {(cnt >= 30).sum()}", flush=True)
    if a.archive and not a.keep:
        shutil.rmtree(work)
        print(f"removed {work}", flush=True)


def sym_maps():
    """[8, 363] point maps for the 8 board symmetries (pass and PAD fixed); same as task2.foxdata."""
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


def hash_cmd(a):
    hs = [canon_hash(np.load(p, mmap_mode="r")["moves"], a.hash_len) for p in a.seq]
    for p, h in zip(a.seq, hs):
        print(f"{p}: {len(h)} games", flush=True)
    np.save(a.out, np.unique(np.concatenate(hs)))


def select(a):
    parts = [np.load(p) for p in sorted(sum((glob.glob(p) for p in a.parts), []))]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    fm, pb, pw, br, wr, yr = (cat(k) for k in ("moves", "pb", "pw", "br", "wr", "year"))
    fh = canon_hash(fm, a.hash_len)
    in_comp = np.isin(fh, np.load(a.comp))
    _, first = np.unique(fh, return_index=True)
    uniq = np.zeros(len(fh), bool)
    uniq[first] = True
    keep = np.flatnonzero(uniq & ~in_comp)
    print(f"{len(fm)} Fox games: {in_comp.sum()} match a competition game, {(~uniq).sum()} Fox duplicates "
          f"(incl. matches); {len(keep)} left", flush=True)
    # one row per (game, side); an account's rows = its black and white games
    g = np.concatenate([keep, keep])
    own = np.concatenate([np.zeros(len(keep), np.int8), np.ones(len(keep), np.int8)])
    acct = np.concatenate([pb[keep], pw[keep]])
    rank = np.concatenate([br[keep], wr[keep]])
    names, inv, cnt = np.unique(acct, return_inverse=True, return_counts=True)
    for t in (10, 20, 30, 50, 100, 200):
        print(f"  accounts with >= {t:3d} games: {(cnt >= t).sum():6d}  rows {cnt[cnt >= t].sum():8d}"
              f"  rows capped at {a.max_games}: {np.minimum(cnt[cnt >= t], a.max_games).sum():8d}", flush=True)
    rng = np.random.default_rng(a.seed)
    # random class order, rows grouped by class: the first k classes (a prefix of the rows) are a random subset,
    # so the GPU side can embed / train on a prefix first (scaling curve)
    ok = np.flatnonzero(cnt >= a.min_games)
    if a.prev:  # E-142: only accounts not in an earlier selection; merge the result onto the earlier merged seq
        old = np.load(a.prev)["account"]
        new = ~np.isin(names[ok], old)
        print(f"--prev: {len(old)} accounts already selected, {(~new).sum()} of them found here; "
              f"{new.sum()} new accounts with >= {a.min_games} games", flush=True)
        assert (~new).sum() == len(old)
        ok = ok[new]
    ok = rng.permutation(ok)
    if a.max_accounts:
        ok = ok[:a.max_accounts]
    by_acct = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt)])
    rows = []
    for c in ok:  # cap games per account (random subset, both colours together)
        r = by_acct[starts[c]:starts[c + 1]]
        rows.append(np.sort(rng.permutation(r)[:a.max_games]))
    lab = np.concatenate([np.full(len(r), k) for k, r in enumerate(rows)])
    rows = np.concatenate(rows)
    per = np.bincount(lab)
    print(f"selected {len(ok)} accounts, {len(rows)} rows (games/account min {per.min()} median "
          f"{int(np.median(per))} max {per.max()}; white {own[rows].mean():.3f}); distinct games "
          f"{len(np.unique(g[rows]))}", flush=True)
    rk, rc = np.unique(rank[rows], return_counts=True)
    print("  ranks: " + " ".join(f"{k}:{c}" for k, c in sorted(zip(rk, rc), key=lambda t: -t[1])[:12]), flush=True)
    yk, yc = np.unique(yr[g[rows]], return_counts=True)
    print("  years: " + " ".join(f"{k}:{c}" for k, c in zip(yk, yc)), flush=True)
    np.savez(a.out + ".tmp.npz", moves=fm[g[rows]], own=own[rows], label=lab.astype(np.int32),
             rank=rank[rows], year=yr[g[rows]], game=g[rows].astype(np.int64), account=names[ok])
    Path(a.out + ".tmp.npz").replace(a.out)
    print(f"wrote {a.out}", flush=True)


def merge(a):
    d = dict(np.load(a.seq, allow_pickle=False))
    f = dict(np.load(a.fox))
    if a.fox_classes:  # rows are grouped by class in random class order: keep the first k classes (a prefix)
        k = np.flatnonzero(f["label"] < a.fox_classes)
        assert (k == np.arange(len(k))).all()
        f = {key: (v[:len(k)] if v.ndim and len(v) == len(f["label"]) else v) for key, v in f.items()}
    n0, n = len(d["moves"]), len(f["moves"])
    base = int(d["label"].max()) + 1
    add = {"moves": f["moves"], "hd": np.zeros(n, d["hd"].dtype), "own": f["own"].astype(d["own"].dtype),
           "group": np.full(n, FOX_GROUP, d["group"].dtype), "label": (base + f["label"]).astype(d["label"].dtype),
           "player": np.full(n, -1, d["player"].dtype)}
    per_row = [k for k, v in d.items() if v.ndim >= 1 and len(v) == n0]
    assert set(per_row) == set(add), (sorted(per_row), sorted(add))
    for k, v in add.items():
        assert d[k].shape[1:] == v.shape[1:], k
        d[k] = np.concatenate([d[k], v])
    if "n_classes" in d:
        d["n_classes"] = np.array(base + int(f["label"].max()) + 1)
    np.savez(a.out + ".tmp.npz", **d)
    Path(a.out + ".tmp.npz").replace(a.out)
    print(f"wrote {a.out}: {n0} competition rows + {n} Fox rows (group {FOX_GROUP}, labels {base}..."
          f"{base + int(f['label'].max())})", flush=True)


def prefill(a):
    """Start a kgid dump for the merged seq from the competition-only dump: the merged seq keeps the competition
    rows as its prefix and dump chunk c uses seed embed_seed + c, so every chunk fully inside the old dump is
    identical; copy those and mark them done (kgid.py dump then only runs the Fox chunks)."""
    src, dst = Path(a.src), Path(a.dst)
    meta = json.loads((src / "dump_meta.json").read_text())
    n_new, chunk = len(np.load(a.seq[0], mmap_mode="r")["moves"]), meta["chunk"]
    Zs = np.load(src / "dump_z.npy", mmap_mode="r")
    K = Zs.shape[1]
    n_full = meta["rows"] // chunk  # chunks fully inside the old dump
    n_ch = -(-n_new // chunk)
    dst.mkdir(parents=True, exist_ok=False)
    mm = lambda n, shape, dt: np.lib.format.open_memmap(dst / n, mode="w+", dtype=dt, shape=shape)
    Z, TU, NV = mm("dump_z.npy", (n_new, K, 256), np.float16), mm("dump_turns.npy", (n_new, K), np.int16), \
        mm("dump_nv.npy", (n_new,), np.int16)
    TUs, NVs = np.load(src / "dump_turns.npy", mmap_mode="r"), np.load(src / "dump_nv.npy")
    end = n_full * chunk
    for i in range(0, end, 20000):
        j = min(end, i + 20000)
        Z[i:j], TU[i:j] = Zs[i:j], TUs[i:j]
    NV[:end] = NVs[:end]
    Z.flush(), TU.flush(), NV.flush()
    done = np.zeros(n_ch, bool)
    done[:n_full] = True
    np.save(dst / "dump_done.npy", done)
    (dst / "best.pt").symlink_to((src / "best.pt").resolve())
    print(f"prefilled {dst}: {n_new} rows, {n_full}/{n_ch} chunks copied from {src} (K {K}, seed {meta['seed']}, "
          f"step {meta['step']}); run kgid.py dump --embed_k {K} --embed_seed {meta['seed']} for the rest", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "hash", "select", "merge", "prefill"])
    ap.add_argument("--archive", default="", help="scan: first volume (.7z.001); empty = --work already extracted")
    ap.add_argument("--work", default="")
    ap.add_argument("--keep", action="store_true", help="scan: keep the extracted files")
    ap.add_argument("--out", default="")
    ap.add_argument("--min_moves", type=int, default=50)
    ap.add_argument("--seq", nargs="+", default=[])
    ap.add_argument("--parts", nargs="+", default=[])
    ap.add_argument("--comp", default="comp_hash.npy")
    ap.add_argument("--fox", default="")
    ap.add_argument("--src", default="", help="prefill: competition-only kgid dump dir")
    ap.add_argument("--dst", default="", help="prefill: new dump dir (must not exist)")
    ap.add_argument("--hash_len", type=int, default=60)
    ap.add_argument("--min_games", type=int, default=30)
    ap.add_argument("--max_games", type=int, default=100)
    ap.add_argument("--max_accounts", type=int, default=0)
    ap.add_argument("--prev", default="", help="select: earlier selection (.npz); its accounts are left out")
    ap.add_argument("--fox_classes", type=int, default=0, help="merge: only the first k Fox classes (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "merge":
        a.seq = a.seq[0]
    {"scan": scan, "hash": hash_cmd, "select": select, "merge": merge, "prefill": prefill}[a.cmd](a)


if __name__ == "__main__":
    main()
