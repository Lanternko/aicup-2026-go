"""Local move-centered tactical response (5x5 / 7x7) & unordered opening fuseki Bayes factors (Track 2).

    python -m task1.localpat --diag runs/diag --seq data/seq/task1v2_seq.npz

Complements task1/joseki.py (fixed corner boxes, no captures) with three orthogonal discrete decision signals:
  1. loc5: 5x5 local pattern centered on opponent's previous move (with off-board edge markers, real captures,
     8-fold dihedral canonicalization, choice = relative response in 5x5 or tenuki). Works across all 256 moves
     and directly targets White games (which constantly respond to Black).
  2. loc7: 7x7 local pattern centered on opponent's previous move (captures knight's moves, jumps, pincers).
  3. fus:  unordered whole-board opening state (moves 0..15, 8-fold canonicalized), immune to move-order
     transpositions that break verify2's prefix_len features.

All three use the exact same Dirichlet-smoothed log Bayes factor (llr) against half-A population as joseki.py,
and are evaluated on H1 4-fold both standalone, on top of V, and incrementally on top of V + Jos (E-141).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from numba import njit
from scipy import sparse

from . import joseki as JOS

RANK_W = np.exp(-np.arange(5))


def _sym_coords(r: int) -> np.ndarray:
    """[8, (2r+1)^2] mapping: for symmetry s and raw patch index p=(dy+r)*(2r+1)+(dx+r),
    returns the canonical patch index."""
    w = 2 * r + 1
    out = np.empty((8, w * w), np.int32)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            p = (dy + r) * w + (dx + r)
            pts = [
                (dy, dx), (dy, -dx), (-dy, dx), (-dy, -dx),
                (dx, dy), (dx, -dy), (-dx, dy), (-dx, -dy),
            ]
            for s, (ay, ax) in enumerate(pts):
                out[s, p] = (ay + r) * w + (ax + r)
    return out


def _board_sym_coords() -> np.ndarray:
    """[8, 361] mapping for 19x19 board 8-fold dihedral symmetries."""
    out = np.empty((8, 361), np.int32)
    for y in range(19):
        for x in range(19):
            p = y * 19 + x
            pts = [
                (y, x), (y, 18 - x), (18 - y, x), (18 - y, 18 - x),
                (x, y), (x, 18 - y), (18 - x, y), (18 - x, 18 - y),
            ]
            for s, (ay, ax) in enumerate(pts):
                out[s, p] = ay * 19 + ax
    return out


@njit(cache=True)
def _step_board(board, m, me, stack, members, seen, libmark, stamp):
    """Play stone `me` (1 or 2) at `m` (0..360) with standard Go captures."""
    if m < 0 or m >= 361 or board[m] != 0:
        return stamp
    board[m] = me
    opp = 3 - me
    y = m // 19
    x = m % 19
    # Check 4 neighbors for opponent captures
    for d in range(4):
        ny = y + (-1 if d == 0 else (1 if d == 1 else 0))
        nx = x + (-1 if d == 2 else (1 if d == 3 else 0))
        if ny < 0 or ny >= 19 or nx < 0 or nx >= 19:
            continue
        r = ny * 19 + nx
        if board[r] != opp:
            continue
        stamp += 1
        top = 0
        stack[0] = r
        seen[r] = stamp
        n_m = 0
        n_l = 0
        while top >= 0:
            u = stack[top]
            top -= 1
            members[n_m] = u
            n_m += 1
            uy = u // 19
            ux = u % 19
            for dd in range(4):
                vy = uy + (-1 if dd == 0 else (1 if dd == 1 else 0))
                vx = ux + (-1 if dd == 2 else (1 if dd == 3 else 0))
                if vy < 0 or vy >= 19 or vx < 0 or vx >= 19:
                    continue
                v = vy * 19 + vx
                bv = board[v]
                if bv == 0:
                    if libmark[v] != stamp:
                        libmark[v] = stamp
                        n_l += 1
                elif bv == opp and seen[v] != stamp:
                    seen[v] = stamp
                    top += 1
                    stack[top] = v
        if n_l == 0:
            for k in range(n_m):
                board[members[k]] = 0
    return stamp


@njit(cache=True)
def _extract_local(moves, own, r, max_turn, sym, ztab):
    """Extract (row, key, choice) for local (2r+1)x(2r+1) patches centered on prev move."""
    N, Tmax = moves.shape
    T = max_turn if max_turn < Tmax else Tmax
    w = 2 * r + 1
    P = w * w
    # Count max possible events
    max_ev = N * (T // 2 + 1)
    out_r = np.empty(max_ev, np.int32)
    out_k = np.empty(max_ev, np.uint64)
    out_c = np.empty(max_ev, np.int16)
    cnt = 0

    board = np.zeros(361, np.int8)
    stack = np.empty(361, np.int32)
    members = np.empty(361, np.int32)
    seen = np.zeros(361, np.int64)
    libmark = np.zeros(361, np.int64)
    stamp = 0
    patch = np.empty(P, np.int8)

    for g in range(N):
        for p in range(361):
            board[p] = 0
        own_col = 1 if own[g] == 0 else 2
        prev = -1
        for t in range(T):
            mv = int(moves[g, t])
            if mv >= 361:
                break
            me = 1 if (t & 1) == 0 else 2
            if me == own_col and prev >= 0 and prev < 361:
                py = prev // 19
                px = prev % 19
                idx = 0
                for dy in range(-r, r + 1):
                    yy = py + dy
                    for dx in range(-r, r + 1):
                        xx = px + dx
                        if yy < 0 or yy >= 19 or xx < 0 or xx >= 19:
                            patch[idx] = 3
                        else:
                            b = board[yy * 19 + xx]
                            if b == 0:
                                patch[idx] = 0
                            elif b == own_col:
                                patch[idx] = 1
                            else:
                                patch[idx] = 2
                        idx += 1
                # Compute 8 symmetry hashes
                best_h = np.uint64(18446744073709551615)
                best_s = 0
                for s in range(8):
                    h = np.uint64(0)
                    for idx in range(P):
                        v = patch[idx]
                        if v != 0:
                            h ^= ztab[sym[s, idx], v]
                    if h < best_h:
                        best_h = h
                        best_s = s
                my = mv // 19
                mx = mv % 19
                dy = my - py
                dx = mx - px
                if dy >= -r and dy <= r and dx >= -r and dx <= r:
                    ch = sym[best_s, (dy + r) * w + (dx + r)]
                else:
                    ch = P  # tenuki
                out_r[cnt] = g
                out_k[cnt] = best_h
                out_c[cnt] = ch
                cnt += 1
            stamp = _step_board(board, mv, me, stack, members, seen, libmark, stamp)
            prev = mv
    return out_r[:cnt], out_k[:cnt], out_c[:cnt]


@njit(cache=True)
def _extract_fuseki(moves, own, max_turn, bsym, ztab):
    """Extract (row, key, choice) for unordered whole-board opening states (turns < max_turn)."""
    N, Tmax = moves.shape
    T = max_turn if max_turn < Tmax else Tmax
    max_ev = N * (T // 2 + 1)
    out_r = np.empty(max_ev, np.int32)
    out_k = np.empty(max_ev, np.uint64)
    out_c = np.empty(max_ev, np.int16)
    cnt = 0

    h = np.zeros(8, np.uint64)
    for g in range(N):
        for s in range(8):
            h[s] = np.uint64(0)
        own_col = 1 if own[g] == 0 else 2
        for t in range(T):
            mv = int(moves[g, t])
            if mv >= 361:
                break
            me = 1 if (t & 1) == 0 else 2
            if me == own_col:
                best_h = h[0]
                best_s = 0
                for s in range(1, 8):
                    if h[s] < best_h:
                        best_h = h[s]
                        best_s = s
                # Tie-break choice if symmetric (e.g. empty board or diagonal symmetry)
                best_c = bsym[best_s, mv]
                for s in range(8):
                    if h[s] == best_h:
                        c = bsym[s, mv]
                        if c < best_c:
                            best_c = c
                out_r[cnt] = g
                out_k[cnt] = best_h
                out_c[cnt] = best_c
                cnt += 1
            c_idx = 0 if me == own_col else 1
            for s in range(8):
                h[s] ^= ztab[bsym[s, mv], c_idx]
    return out_r[:cnt], out_k[:cnt], out_c[:cnt]


def run_spec(name, kind, param, max_turn, alphas, moves, own, pop_rows, fold_rows, diags, jos_S):
    t0 = time.time()
    rng = np.random.default_rng(100 + param)
    if kind == "local":
        r = param
        P = (2 * r + 1) ** 2
        NC = P + 1
        sym = _sym_coords(r)
        ztab = rng.integers(1, 2 ** 62, size=(P, 4), dtype=np.uint64)
        _, pk, pc = _extract_local(moves[pop_rows], own[pop_rows], r, max_turn, sym, ztab)
        fr, fk, fc = _extract_local(moves[fold_rows], own[fold_rows], r, max_turn, sym, ztab)
    else:
        NC = 361
        bsym = _board_sym_coords()
        ztab = rng.integers(1, 2 ** 62, size=(361, 2), dtype=np.uint64)
        _, pk, pc = _extract_fuseki(moves[pop_rows], own[pop_rows], max_turn, bsym, ztab)
        fr, fk, fc = _extract_fuseki(moves[fold_rows], own[fold_rows], max_turn, bsym, ztab)

    pop_tbl = JOS.pop_tables(pk, pc, NC)
    print(f"[{name}] events: pop={len(pk)}, folds={len(fk)}, {time.time() - t0:.1f}s", flush=True)

    # Map fold_rows -> local index
    f_idx = lambda er: np.searchsorted(fold_rows, er)
    out_S = {}
    for al in alphas:
        base_all, lone_all, sizes_all, black_all = [], [], [], []
        ws = [0.05, 0.1, 0.2, 0.35, 0.5]
        add_V = {w: [] for w in ws}
        add_VJ = {w: [] for w in ws}
        vj_base = []
        S_folds = []
        for fi, d in enumerate(diags):
            SV, truth, sizes = d["V"], d["truth"], d["sizes"]
            ce, co, qe, qo = d["cand_erow"], d["cand_owner"], d["query_erow"], d["query_owner"]
            nq, ncand = len(truth), co.max() + 1
            ci, qi = f_idx(ce), f_idx(qe)

            # Build per-row index slices for fold events
            order = np.argsort(fr, kind="stable")
            bounds = np.searchsorted(fr[order], np.arange(len(fold_rows) + 1))

            def gather(rows, owners):
                ek, ec, eo = [], [], []
                for idx_i, r_i in enumerate(rows):
                    e = order[bounds[r_i]:bounds[r_i + 1]]
                    if len(e):
                        ek.append(fk[e]); ec.append(fc[e])
                        eo.append(np.full(len(e), owners[idx_i], np.int32))
                return np.concatenate(ek), np.concatenate(ec), np.concatenate(eo)

            ck, cc, cown = gather(ci, co)
            qk, qc, qown = gather(qi, qo)
            J, _ = JOS.llr(pop_tbl, NC, ck, cc, cown, ncand, qk, qc, qown, nq, al)
            S_folds.append(J)

            base_all.append(JOS.score(SV, truth))
            lone_all.append(JOS.score(J, truth))
            sizes_all.append(sizes)
            q_blk = np.zeros(nq)
            np.add.at(q_blk, qo, (own[qe] == 0).astype(np.float64))
            black_all.append(q_blk / np.bincount(qo, minlength=nq))

            # Full-pool z-score blend (cleaner than top-20 only!)
            Vz = JOS.zs(SV)
            Jz = JOS.zs(J)
            Joz = JOS.zs(jos_S[fi])
            VJ = Vz + 0.15 * Joz
            vj_base.append(JOS.score(VJ, truth))
            for w in ws:
                add_V[w].append(JOS.score(Vz + w * Jz, truth))
                add_VJ[w].append(JOS.score(VJ + w * Jz, truth))

        base = np.concatenate(base_all)
        lone = np.concatenate(lone_all)
        vjb = np.concatenate(vj_base)
        blk = np.concatenate(black_all)
        sz = np.concatenate(sizes_all)
        best_w = max(ws, key=lambda w: np.concatenate(add_V[w]).mean())
        best_s = np.concatenate(add_V[best_w])
        dV = best_s - base
        best_wj = max(ws, key=lambda w: np.concatenate(add_VJ[w]).mean())
        best_sj = np.concatenate(add_VJ[best_wj])
        dVJ = best_sj - vjb
        allW = blk == 0.0
        allB = blk == 1.0
        print(
            f"  [{name} a={al}] lone={lone.mean():.4f} | "
            f"V+{best_w}*J={best_s.mean():.4f} ({dV.mean():+.4f}+-{dV.std()/np.sqrt(len(dV)):.4f}) "
            f"[W:{dV[allW].mean():+.4f} B:{dV[allB].mean():+.4f} @1:{dV[sz==1].mean():+.4f}] | "
            f"on V+Jos: {dVJ.mean():+.4f}+-{dVJ.std()/np.sqrt(len(dVJ)):.4f} (w={best_wj})",
            flush=True,
        )
        out_S[f"{name}_a{al}"] = S_folds
    return out_S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", default="runs/diag")
    ap.add_argument("--seq", default="data/seq/task1v2_seq.npz")
    ap.add_argument("--pop", type=int, default=200000)
    ap.add_argument("--save", default="runs/localpat/S_localpat.npz")
    a = ap.parse_args()

    s = np.load(a.seq)
    moves, own, group = s["moves"], s["own"], s["group"]
    rng = np.random.default_rng(0)
    pop_rows = np.flatnonzero(group == 0)
    pop_rows = np.sort(rng.choice(pop_rows, min(a.pop, len(pop_rows)), replace=False))
    diags = [np.load(Path(a.diag) / f"S_fold{fi}.npz") for fi in range(4)]
    fold_rows = np.unique(np.concatenate([np.concatenate([d["cand_erow"], d["query_erow"]]) for d in diags]))
    assert not np.isin(fold_rows, pop_rows).any()

    # Baseline corner joseki (R8, T256, alpha=0.5) for incremental comparison
    t0 = time.time()
    _, pk, pc, _ = JOS.events(moves[pop_rows], own[pop_rows], 8, 256)
    P_jos = JOS.pop_tables(pk, pc, 65)
    jos_S = []
    for d in diags:
        ce, co, qe, qo = d["cand_erow"], d["cand_owner"], d["query_erow"], d["query_owner"]
        er, ck, cc, _ = JOS.events(moves[ce], own[ce], 8, 256)
        qr, qk, qc, _ = JOS.events(moves[qe], own[qe], 8, 256)
        J, _ = JOS.llr(P_jos, 65, ck, cc, co[er], co.max() + 1, qk, qc, qo[qr], len(d["truth"]), 0.5)
        jos_S.append(J)
    base_v = np.concatenate([JOS.score(d["V"], d["truth"]) for d in diags]).mean()
    vj_s = np.concatenate([JOS.score(JOS.zs(d["V"]) + 0.15 * JOS.zs(j), d["truth"]) for d, j in zip(diags, jos_S)]).mean()
    print(f"Baseline V={base_v:.4f}, V+0.15*Jos(R8)={vj_s:.4f} ({vj_s - base_v:+.4f}), prep {time.time()-t0:.1f}s", flush=True)

    saved = {}
    for name, kind, param, T, alphas in [
        ("loc5_T256", "local", 2, 256, [0.5, 2.0]),
        ("loc5_T80",  "local", 2, 80,  [0.5, 2.0]),
        ("loc7_T256", "local", 3, 256, [0.5, 2.0]),
        ("fus_T16",   "fuseki", 16, 16, [0.5, 2.0]),
    ]:
        saved.update(run_spec(name, kind, param, T, alphas, moves, own, pop_rows, fold_rows, diags, jos_S))

    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        flat = {}
        for k, flist in saved.items():
            for fi, mat in enumerate(flist):
                flat[f"{k}_f{fi}"] = mat.astype(np.float32)
        np.savez_compressed(a.save, **flat)
        print(f"Saved {a.save}", flush=True)


if __name__ == "__main__":
    main()
