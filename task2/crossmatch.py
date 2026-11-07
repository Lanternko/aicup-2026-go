"""Do Task 2 test players reappear elsewhere? Style matching with the Task 1 LDA embedding (black games).

Checks for black Task 2 test questions:
  * against the Task 1 candidate pools (100 games each);
  * against the other black Task 2 test questions.
Controls: Task 1 queries -> Task 1 candidates (true matches), Task 2 validation questions -> Task 1
candidates (no match possible), and two disjoint 10-game chunks of the same Task 1 candidate (true
question-to-question match) vs chunks of different candidates.

    python -m task2.crossmatch
"""
from __future__ import annotations

import numpy as np

import task1.evalkit as E1
from task1.baseline import fit_model, player_means

from . import evalkit as E


def unit(X, c):
    X = X - c
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def pct(x):
    return np.percentile(x, [10, 50, 90, 99]).round(3)


def main():
    rng = np.random.default_rng(0)
    train = E1.load_train_black()
    split = E.get_split(E.load_train())
    val = set(split["val_players"])
    keep = np.flatnonzero(~train.meta.player_id.isin(val).to_numpy())
    keep = rng.choice(keep, min(len(keep), 300_000), replace=False)
    emb = fit_model({"method": "lda"}, train.take(keep))
    center = emb(train.take(keep[:50_000])).mean(0)

    def qmeans(g, owner, n):
        return unit(player_means(emb(g), owner, n), center)

    pools, t1q = {}, {}
    for sp in ("public", "private"):
        f = E1.test_fold(sp)
        pools[sp] = qmeans(f.cand, f.cand_owner, len(f.cand_ids))
        t1q[sp] = qmeans(f.query, f.query_owner, len(f.question_ids))

    def top(Q, C, exclude_self=False):
        S = Q @ C.T
        if exclude_self:
            np.fill_diagonal(S, -9)
        s = np.sort(S, 1)
        return s[:, -1], s[:, -1] - s[:, -2]

    print("== vs Task 1 candidate pools (top-1 cosine, gap to 2nd) ==")
    for sp in ("public", "private"):
        s, gap = top(t1q[sp], pools[sp])
        print(f"POS t1 query {sp:7s} -> pool : top1 {pct(s)} gap {pct(gap)}")
    # negative: task2 validation questions (black) vs pools
    qs = [q for q in split["questions"] if q["color"] == "B"]
    g2 = E.load_train()
    rows, owner = E.question_rows(g2, qs)
    Qv = qmeans(g2.take(rows), owner, len(qs))
    for sp in ("public", "private"):
        s, gap = top(Qv, pools[sp])
        print(f"NEG t2 val    -> {sp:7s} pool : top1 {pct(s)} gap {pct(gap)}")
    t2 = {}
    for sp in ("public", "private"):
        tg, qids, tow = E.load_test(sp)
        cols = tg.meta.groupby(tow).color.first().to_numpy()
        b = np.flatnonzero(cols == "B")
        Q = qmeans(tg, tow, len(qids))[b]
        t2[sp] = (Q, np.array(qids)[b])
        for psp in ("public", "private"):
            s, gap = top(Q, pools[psp])
            print(f"TEST t2 {sp:7s}({len(b)}) -> {psp:7s} pool : top1 {pct(s)} gap {pct(gap)}")

    print("== question to question ==")
    # positive: two disjoint 10-game chunks per task1 public candidate
    f = E1.test_fold("public")
    A, B = [], []
    for i in range(len(f.cand_ids)):
        r = rng.permutation(np.flatnonzero(f.cand_owner == i))
        A.append(r[:10]); B.append(r[10:20])
    A, B = np.concatenate(A), np.concatenate(B)
    o = np.repeat(np.arange(len(f.cand_ids)), 10)
    QA = qmeans(f.cand.take(A), o, len(f.cand_ids))
    QB = qmeans(f.cand.take(B), o, len(f.cand_ids))
    S = QA @ QB.T
    print(f"POS chunk same player cos {pct(np.diag(S))}; top1 is same player {np.mean(S.argmax(1) == np.arange(len(S))):.3f}")
    np.fill_diagonal(S, -9)
    print(f"NEG chunk best other player cos {pct(S.max(1))}")
    s, _ = top(t1q["public"], t1q["public"], True)
    print(f"REF t1 public queries among themselves (assumed distinct): top1 {pct(s)}")
    Q = np.concatenate([t2["public"][0], t2["private"][0]])
    ids = np.concatenate([t2["public"][1], t2["private"][1]])
    S = Q @ Q.T
    np.fill_diagonal(S, -9)
    s = S.max(1)
    print(f"TEST t2 black questions among themselves ({len(Q)}): top1 {pct(s)}")
    for thr in (0.5, 0.6, 0.7, 0.8):
        print(f"  pairs with cos > {thr}: {int((np.triu(S, 1) > thr).sum())}")
    np.savez("data/task2_probs/crossmatch.npz", S=S, ids=ids)


if __name__ == "__main__":
    main()
