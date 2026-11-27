"""Test-like validation weights and paired comparisons for Task 2.

    python -m task2.valkit weights                      # -> data/task2_probs/valweights.npz
    python -m task2.valkit cmp A B [--prior P.npy]      # A, B: names of data/task2_probs/<name>_{val,public,private}.npz

Why: about 80% of the validation questions' opponents are training players but only 40-60% of the
test questions' are, so anything that uses the opponent side looks better on validation than it is.
The observable trace of that is the opponent fingerprint (the opponent's first K own moves equal
exactly one training player's opening, K = 10/8/6/5/4): per question the fraction of games with such
a match is ``m``. ``weights`` fits a val-vs-test logistic model on (m, m^2, one-hot num_games) over
the 4000 validation and 800 test questions and turns it into density-ratio weights w = p/(1-p),
normalised to mean 1 and clipped to [0.1, 10]. The test side's index uses all training players,
the validation side's leaves the validation players out (as for the real fingerprint feature).

``cmp`` scores A and B on validation (plain and weighted, optionally also reweighted to a rank
prior ``--prior``, a length-10 array of test rank shares), with a paired bootstrap over validation
players (questions of one player are not independent), and counts the public / private questions
on which A and B disagree, with the standard error of the public score difference that those
disagreements imply (per-question score differences estimated on the validation questions where
the two disagree).
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np
import pandas as pd

from . import evalkit as E

PROBS = Path("data/task2_probs")
FD = Path("data/features/opp")  # opponent-side opening tokens (copied from the opptest2 scratchpad)
KS = (10, 8, 6, 5, 4)
OC = [f"open{i}" for i in range(10)]
WPATH = PROBS / "valweights.npz"


def _index(own, mask):
    O = own[OC].to_numpy()
    col = own.color.to_numpy()
    pid = own.player_id.to_numpy()
    idx = {K: collections.defaultdict(set) for K in KS}
    for i in np.flatnonzero(mask & (own.hd.to_numpy() <= 1)):
        for K in KS:
            if O[i, K - 1] >= 0:
                idx[K][(col[i], O[i, :K].tobytes())].add(pid[i])
    return idx


def _matched(idx, O, col):
    out = np.zeros(len(O), bool)
    for j, (o, c) in enumerate(zip(O, col)):
        for K in KS:
            if o[K - 1] < 0:
                continue
            m = idx[K].get((c, o[:K].tobytes()))
            if m and len(m) <= 1:
                out[j] = True
                break
    return out


def covariates():
    own = pd.concat([pd.read_parquet(Path("data/features") / f"train_{r}.parquet",
                                     columns=["player_id", "game_id", "color", "hd"] + OC) for r in E.RANKS],
                    ignore_index=True)
    opp = pd.concat([pd.read_parquet(FD / f"train_{r}.parquet", columns=["player_id", "game_id", "color"] + OC)
                     for r in E.RANKS], ignore_index=True)
    assert (own.game_id.values == opp.game_id.values).all()
    split = E.get_split(E.load_train())
    qs = split["questions"]
    val = set(split["val_players"])
    truth = np.array([E.RANKS.index(q["rank"]) for q in qs])
    s = np.load("data/seq/task2_seq.npz")
    assert (s["val_truth"] == truth).all(), "validation question order mismatch"
    key = pd.Series(np.arange(len(opp)), index=pd.MultiIndex.from_frame(opp[["player_id", "game_id"]]))
    rows = key.loc[[(q["player_id"], x) for q in qs for x in q["games"]]].to_numpy()
    owner = np.repeat(np.arange(len(qs)), [q["n"] for q in qs])
    mv = _matched(_index(own, ~own.player_id.isin(val).to_numpy()), opp[OC].to_numpy()[rows],
                  opp.color.to_numpy()[rows])
    n_val = np.bincount(owner, minlength=len(qs))
    m_val = np.bincount(owner, weights=mv, minlength=len(qs)) / n_val
    idx_all = _index(own, np.ones(len(own), bool))
    m_test, n_test = [], []
    for sp in ("public", "private"):
        d = pd.read_parquet(FD / f"opp_{sp}.parquet")
        _, qids, _ = E.load_test(sp)
        pos = {q: i for i, q in enumerate(qids)}
        ow = d.player_id.map(pos).to_numpy()
        mt = _matched(idx_all, d[OC].to_numpy(), d.color.to_numpy())
        nt = np.bincount(ow, minlength=len(qids))
        m_test.append(np.bincount(ow, weights=mt, minlength=len(qids)) / nt)
        n_test.append(nt)
    players = np.array([q["player_id"] for q in qs])
    return m_val, n_val, np.concatenate(m_test), np.concatenate(n_test), players, truth


def fit_weights():
    from sklearn.linear_model import LogisticRegression
    m_val, n_val, m_test, n_test, players, truth = covariates()

    def X(m, n):
        return np.column_stack([m, m ** 2] + [(n == k).astype(float) for k in (5, 10, 15, 20)])

    Xa = np.vstack([X(m_val, n_val), X(m_test, n_test)])
    y = np.r_[np.zeros(len(m_val)), np.ones(len(m_test))]
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(Xa, y)
    p = clf.predict_proba(X(m_val, n_val))[:, 1]
    w = p / (1 - p)
    w = np.clip(w / w.mean(), 0.1, 10)
    w /= w.mean()
    np.savez(WPATH, w=w, m_val=m_val, n_val=n_val, m_test=m_test, n_test=n_test, players=players, truth=truth)
    ess = w.sum() ** 2 / (w ** 2).sum()
    print(f"opponent-fingerprint match fraction: val {m_val.mean():.3f}  test {m_test.mean():.3f} "
          f"(public {m_test[:400].mean():.3f}, private {m_test[400:].mean():.3f})")
    print(f"weighted val m {np.average(m_val, weights=w):.3f}; effective n {ess:.0f}/{len(w)}; "
          f"w range {w.min():.2f}-{w.max():.2f}")
    for k in (5, 10, 15, 20):
        print(f"  n={k}: val share {(n_val == k).mean():.3f} -> weighted {w[n_val == k].sum() / w.sum():.3f}; "
              f"test {(n_test == k).mean():.3f}")
    print(f"wrote {WPATH}")


def _load(name):
    out = {sp: np.load(PROBS / f"{name}_{sp}.npz") for sp in ("val", "public", "private")}
    return {sp: (z["logp"], list(z["qids"]) if "qids" in z else None) for sp, z in out.items()}


def compare(a, b, prior=None, n_boot=2000):
    W = np.load(WPATH, allow_pickle=True)
    w0, truth, players = W["w"], W["truth"], W["players"]
    A, B = _load(a), _load(b)
    sa = E.score(E.decide(np.exp(A["val"][0])), truth)
    sb = E.score(E.decide(np.exp(B["val"][0])), truth)
    schemes = {"plain": np.ones_like(w0), "test-like": w0}
    if prior is not None:
        pr = np.asarray(prior, float) / np.sum(prior)
        schemes["test-like+prior"] = w0 * pr[truth] / 0.1
    up, inv = np.unique(players, return_inverse=True)
    rng = np.random.default_rng(0)
    print(f"{'weights':16s} {'A':>7s} {'B':>7s} {'B-A':>8s} {'SE':>7s}  P(B>A)")
    for nm, w in schemes.items():
        d = sb - sa
        # paired cluster bootstrap over players
        pw = np.bincount(inv, weights=w, minlength=len(up))
        pd_ = np.bincount(inv, weights=w * d, minlength=len(up))
        idx = rng.integers(0, len(up), (n_boot, len(up)))
        boot = pd_[idx].sum(1) / pw[idx].sum(1)
        print(f"{nm:16s} {np.average(sa, weights=w):7.4f} {np.average(sb, weights=w):7.4f} "
              f"{np.average(d, weights=w):+8.4f} {boot.std():7.4f}  {(boot > 0).mean():.3f}")
    dis_val = E.decide(np.exp(A["val"][0])) != E.decide(np.exp(B["val"][0]))
    if dis_val.sum() >= 20:
        d2 = ((sb - sa)[dis_val] ** 2).mean()
        print(f"val disagreements {dis_val.sum()}/{len(truth)}; mean squared per-question score diff there {d2:.3f}")
    else:  # e.g. a test-only change (prior re-weighting): typical value of the comparisons so far
        d2 = 0.36
        print(f"val disagreements {dis_val.sum()}/{len(truth)} (too few): assuming mean squared score diff {d2}")
    for sp in ("public", "private"):
        (La, qa), (Lb, qb) = A[sp], B[sp]
        assert qa == qb
        k = int((E.decide(np.exp(La)) != E.decide(np.exp(Lb))).sum())
        print(f"{sp}: {k} questions differ -> SE of the {sp} score difference ~ {np.sqrt(k * d2) / len(qa):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["weights", "cmp"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--prior", default="", help=".npy with 10 test rank shares (D..6D)")
    a = ap.parse_args()
    if a.cmd == "weights":
        fit_weights()
    else:
        assert len(a.names) == 2, "cmp needs two names"
        compare(*a.names, prior=np.load(a.prior) if a.prior else None)


if __name__ == "__main__":
    main()
