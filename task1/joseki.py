"""Corner joseki decision points as a top-k re-ranker on H1 -- 11-19 diagnostic (E-141).

    python -m task1.joseki --diag runs/diag --seq data/seq/task1v2_seq.npz [--R 10] [--k 20]

The verifier's opening features compare whole-board prefixes, which stop matching as soon as the two games differ
anywhere. Here every own move is a *local decision*: key = stone configuration of one corner (R x R, own/opponent
colours, the 4 corners and the diagonal folded together), choice = where in that corner the player moves, or
"tenuki" when the opponent just played there and the player answers elsewhere. Same star point -> approach or 3-3,
second approach or not, which 3-3 variation: all are (key, choice) events. Captures are ignored (a stone stays).

Score of candidate c for a question = log Bayes factor of the question's choices under c's own choice counts
(Dirichlet-smoothed towards the population) against the population:
    J = sum over question events (k, a) with n_c(k) > 0 of
        log((n_c(k, a) + alpha * g(a|k)) / (n_c(k) + alpha)) - log g(a|k)
so agreeing on a rare choice counts more and keys the candidate never met count 0. Population g from half-A
training games (group 0). Reported like task1.latein: J alone and V + w * J inside V's top k.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy import sparse

RANK_W = np.exp(-np.arange(5))


def score(S, truth):
    top = np.argsort(-S, 1)[:, :5]
    return ((top == truth[:, None]) * RANK_W).sum(1)


def zs(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)


def tables(R, seed=0):
    rng = np.random.default_rng(seed)
    rnd = rng.integers(1, 2 ** 62, size=(R * R, 2), dtype=np.uint64)
    loc = np.full((4, 2, 363), -1, np.int16)
    zt = np.zeros((4, 2, 363, 2), np.uint64)
    for p in range(361):
        y, x = divmod(p, 19)
        for c in range(4):
            cx = x if c & 1 == 0 else 18 - x
            cy = y if c & 2 == 0 else 18 - y
            if cx < R and cy < R:
                for tr, (a, b) in enumerate(((cy, cx), (cx, cy))):
                    loc[c, tr, p] = a * R + b
                    zt[c, tr, p] = rnd[a * R + b]
    return loc, zt


def events(moves, own, R, max_turn, max_stones=999):
    """-> row, key (uint64), choice (0..R*R-1, R*R = tenuki), turn; one per own move per corner involved."""
    loc, zt = tables(R)
    n = len(moves)
    h = np.zeros((n, 4, 2), np.uint64)
    cnt = np.zeros((n, 4), np.int16)
    out = [[], [], [], []]
    prev = np.full(n, 362, np.int64)
    for i in range(min(max_turn, moves.shape[1])):
        mv = moves[:, i].astype(np.int64)
        mine = own == (i % 2)
        act = mine & (mv < 361)
        for c in range(4):
            h0, h1 = h[:, c, 0], h[:, c, 1]
            l0, l1 = loc[c, 0, mv], loc[c, 1, mv]
            key = np.minimum(h0, h1)
            ch = np.where(h0 < h1, l0, np.where(h1 < h0, l1, np.minimum(l0, l1)))
            inreg = l0 >= 0
            ten = act & ~inreg & (loc[c, 0, prev] >= 0)
            ch = np.where(ten, R * R, ch)
            m = np.flatnonzero(((act & inreg) | ten) & (cnt[:, c] <= max_stones))
            out[0].append(m.astype(np.int32)); out[1].append(key[m]); out[2].append(ch[m].astype(np.int16))
            out[3].append(np.full(len(m), i, np.int16))
            col = mine.astype(np.int64)
            h[:, c, 0] ^= zt[c, 0, mv, col]
            h[:, c, 1] ^= zt[c, 1, mv, col]
            cnt[:, c] += loc[c, 0, mv] >= 0
        prev = mv
    return [np.concatenate(o) for o in out]


def pop_tables(pk, pc, NC):
    """Population counts: sorted unique keys, n(k), sorted key-id * NC + choice, n(k, a)."""
    uk, npk = np.unique(pk, return_counts=True)
    pka, pcnt = np.unique(np.searchsorted(uk, pk) * NC + pc.astype(np.int64), return_counts=True)
    return uk, npk.astype(np.float64), pka, pcnt.astype(np.float64)


def pop_g(P, qk, qc, NC):
    """Smoothed population probability g(a|k) of each event (keys unseen in the population -> 1/30)."""
    uk, npk, pka, pcnt = P
    i = np.minimum(np.searchsorted(uk, qk), len(uk) - 1)
    found = uk[i] == qk
    ka = i * NC + qc.astype(np.int64)
    j = np.minimum(np.searchsorted(pka, ka), len(pka) - 1)
    nka = np.where(found & (pka[j] == ka), pcnt[j], 0.0)
    return (nka + 1.0 / 30) / (np.where(found, npk[i], 0.0) + 1.0)


def llr(P, NC, ck, cc, cown, ncand, qk, qc, qown, nq, alpha):
    """-> J [nq, ncand] log Bayes factor, N [nq, ncand] number of the query unit's events whose key c has met."""
    keep = np.isin(qk, ck)
    qk, qc, qown = qk[keep], qc[keep].astype(np.int64), qown[keep]
    uk = np.unique(ck)
    ckid, qkid = np.searchsorted(uk, ck), np.searchsorted(uk, qk)
    one = np.ones(len(ckid), np.float32)
    B = sparse.csr_matrix((one, (cown, ckid)), shape=(ncand, len(uk))).tocsc()
    A = sparse.csr_matrix((one, (cown, ckid * NC + cc.astype(np.int64))), shape=(ncand, len(uk) * NC)).tocsc()
    g = pop_g(P, qk, qc, NC)
    qka = qkid * NC + qc
    order = np.argsort(qown, kind="stable")
    bounds = np.searchsorted(qown[order], np.arange(nq + 1))
    J, N = np.zeros((nq, ncand), np.float32), np.zeros((nq, ncand), np.float32)
    for q in range(nq):
        e = order[bounds[q]:bounds[q + 1]]
        if not len(e):
            continue
        Aq, Bq = A[:, qka[e]].toarray(), B[:, qkid[e]].toarray()
        term = np.log((Aq + alpha * g[e]) / (Bq + alpha)) - np.log(g[e])
        J[q] = np.where(Bq > 0, term, 0.0).sum(1)
        N[q] = (Bq > 0).sum(1)
    return J, N


class Jos:
    """Verifier feature block (verify2.JOS): per (query game, candidate) joseki log Bayes factors.

    specs: (R, max_turn, alpha). Columns per spec: J, its z-score and rank among the candidates, and the number of
    the game's events whose corner position the candidate has met. Population = a sample of half-A games.
    """

    def __init__(self, seq="data/seq/task1v2_seq.npz", specs=((8, 256, 0.5), (10, 30, 2.0)), pop=200000):
        s = np.load(seq)
        self.moves, self.own, self.specs = s["moves"], s["own"], specs
        rows = np.flatnonzero(s["group"] == 0)
        rows = np.sort(np.random.default_rng(0).choice(rows, min(pop, len(rows)), replace=False))
        self.P = []
        for R, T, _ in specs:
            _, pk, pc, _ = events(self.moves[rows], self.own[rows], R, T)
            self.P.append(pop_tables(pk, pc, R * R + 1))
        self.names = [f"jos{i}_{n}" for i in range(len(specs)) for n in ("J", "z", "rank", "n")]

    def cols(self, f):
        from .verify2 import _zrank
        cr, qr = f.cand.meta.erow.to_numpy(), f.query.meta.erow.to_numpy()
        out = []
        for (R, T, al), P in zip(self.specs, self.P):
            er, ck, cc, _ = events(self.moves[cr], self.own[cr], R, T)
            qg, qk, qc, _ = events(self.moves[qr], self.own[qr], R, T)
            J, N = llr(P, R * R + 1, ck, cc, f.cand_owner[er], len(f.cand_ids), qk, qc, qg, len(qr), al)
            out += [J] + _zrank(J) + [N]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", default="runs/diag")
    ap.add_argument("--seq", default="data/seq/task1v2_seq.npz")
    ap.add_argument("--R", type=int, default=10)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--pop", type=int, default=200000)
    ap.add_argument("--turns", type=int, nargs="+", default=[30, 60, 120, 256])
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.5, 2.0])
    ap.add_argument("--w", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--no_tenuki", action="store_true")
    ap.add_argument("--max_stones", type=int, default=999)
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    t0 = time.time()
    s = np.load(a.seq)
    moves, own, group = s["moves"], s["own"], s["group"]
    R, NC = a.R, a.R * a.R + 1
    rng = np.random.default_rng(0)
    pop_rows = np.flatnonzero(group == 0)
    pop_rows = np.sort(rng.choice(pop_rows, min(a.pop, len(pop_rows)), replace=False))
    diags = [np.load(Path(a.diag) / f"S_fold{fi}.npz") for fi in range(4)]
    fold_rows = np.unique(np.concatenate([np.concatenate([d["cand_erow"], d["query_erow"]]) for d in diags]))
    assert not np.isin(fold_rows, pop_rows).any()
    T = max(a.turns)
    pr, pk, pc, pt = events(moves[pop_rows], own[pop_rows], R, T, a.max_stones)
    fr, fk, fc, ft = events(moves[fold_rows], own[fold_rows], R, T, a.max_stones)
    if a.no_tenuki:
        m = pc < R * R; pr, pk, pc, pt = pr[m], pk[m], pc[m], pt[m]
        m = fc < R * R; fr, fk, fc, ft = fr[m], fk[m], fc[m], ft[m]
    print(f"events: pop {len(pk)} ({len(pop_rows)} games), folds {len(fk)} ({len(fold_rows)} games); {time.time() - t0:.0f}s", flush=True)
    variants = [(t, al) for t in a.turns for al in a.alpha]
    res = {v: {w: [] for w in [None] + a.w} for v in variants}
    full = {v: [] for v in variants}
    sizes_all, black_all, base_all, saved = [], [], [], {}
    for fi, d in enumerate(diags):
        SV, truth, sizes = d["V"], d["truth"], d["sizes"]
        ce, co, qe, qo = d["cand_erow"], d["cand_owner"], d["query_erow"], d["query_owner"]
        nq, ncand = len(truth), co.max() + 1
        top = np.argsort(-SV, 1)[:, :a.k]
        tpos = np.array([np.flatnonzero(top[q] == truth[q])[0] if (top[q] == truth[q]).any() else -1 for q in range(nq)])
        tk = np.where(tpos < 0, a.k + 99, tpos)
        Vk = np.take_along_axis(SV, top, 1)
        base_all.append(score(Vk, tk))
        c_of = np.full(len(fold_rows), -1); c_of[np.searchsorted(fold_rows, ce)] = co
        q_of = np.full(len(fold_rows), -1); q_of[np.searchsorted(fold_rows, qe)] = qo
        for t in a.turns:
            mc = (c_of[fr] >= 0) & (ft < t)
            mq = (q_of[fr] >= 0) & (ft < t)
            ck, cc, cown = fk[mc], fc[mc].astype(np.int64), c_of[fr[mc]]
            qk, qc, qown = fk[mq], fc[mq].astype(np.int64), q_of[fr[mq]]
            keep = np.isin(qk, ck)
            qk, qc, qown = qk[keep], qc[keep], qown[keep]
            uk = np.unique(ck)
            ckid, qkid = np.searchsorted(uk, ck), np.searchsorted(uk, qk)
            B = sparse.csr_matrix((np.ones(len(ckid), np.float32), (cown, ckid)), shape=(ncand, len(uk))).tocsc()
            A = sparse.csr_matrix((np.ones(len(ckid), np.float32), (cown, ckid * NC + cc)),
                                  shape=(ncand, len(uk) * NC)).tocsc()
            # population g(a|k) for the question events
            mp = (pt < t) & np.isin(pk, uk)
            pkid = np.searchsorted(uk, pk[mp])
            npk = np.bincount(pkid, minlength=len(uk)).astype(np.float64)
            pka, pcnt = np.unique(pkid * NC + pc[mp].astype(np.int64), return_counts=True)
            qka = qkid * NC + qc
            j = np.searchsorted(pka, qka)
            hit = (j < len(pka)) & (pka[np.minimum(j, len(pka) - 1)] == qka)
            nka = np.where(hit, pcnt[np.minimum(j, len(pka) - 1)], 0).astype(np.float64)
            g = (nka + 1.0 / 30) / (npk[qkid] + 1.0)
            order = np.argsort(qown, kind="stable")
            bounds = np.searchsorted(qown[order], np.arange(nq + 1))
            for al in a.alpha:
                J = np.zeros((nq, ncand), np.float32)
                for q in range(nq):
                    e = order[bounds[q]:bounds[q + 1]]
                    if not len(e):
                        continue
                    Aq, Bq = A[:, qka[e]].toarray(), B[:, qkid[e]].toarray()
                    term = np.log((Aq + al * g[e]) / (Bq + al)) - np.log(g[e])
                    J[q] = np.where(Bq > 0, term, 0.0).sum(1)
                v = (t, al)
                full[v].append(score(J, truth))
                Jz, Vz = zs(np.take_along_axis(J, top, 1)), zs(Vk)
                for w in res[v]:
                    res[v][w].append(score(Jz if w is None else Vz + w * Jz, tk))
                saved[f"J_f{fi}_T{t}_a{al}"] = J
        sizes_all.append(sizes)
        black_all.append(np.bincount(qo, d["query_black"]) / np.bincount(qo))
        print(f"fold {fi} done ({time.time() - t0:.0f}s); truth in top {a.k}: {(tpos >= 0).mean():.3f}", flush=True)
    sz, bl, b0 = np.concatenate(sizes_all), np.concatenate(black_all), np.concatenate(base_all)
    print(f"\nR={R} tenuki={not a.no_tenuki}  V (top {a.k}): {b0.mean():.4f}  "
          + "  ".join(f"@{n} {b0[sz == n].mean():.4f}" for n in np.unique(sz))
          + f"  | allB {b0[bl == 1].mean():.4f} allW {b0[bl == 0].mean():.4f}")
    for v in variants:
        f = np.concatenate(full[v])
        print(f"== T{v[0]} alpha{v[1]}   J alone over all 600: {f.mean():.4f}  "
              + "  ".join(f"@{n} {f[sz == n].mean():.4f}" for n in np.unique(sz)))
        for w, lst in res[v].items():
            x = np.concatenate(lst)
            dd = x - b0
            lab = "J in top-k" if w is None else f"V + {w} J"
            print(f"  {lab:12s} {x.mean():.4f} ({dd.mean():+.4f} +- {dd.std() / np.sqrt(len(dd)):.4f})  "
                  + "  ".join(f"@{n} {x[sz == n].mean():.4f}" for n in np.unique(sz))
                  + f"  | allB {x[bl == 1].mean():.4f} allW {x[bl == 0].mean():.4f}")
    if a.save:
        np.savez_compressed(a.save, **saved)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
