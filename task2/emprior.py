"""Estimate the test rank prior by EM and re-weight the question posteriors with it (Task 2).

    python -m task2.emprior sim  ens30_opp                 # simulate skewed priors on the validation questions
    python -m task2.emprior make ens30_opp --est smooth --lam 1 --name t2_19_em   # write the submission

The set models are trained and validated with every rank equally likely, so their posteriors carry a
uniform prior; the public predictions lean to the low ranks and forcing equal rank totals (Sinkhorn,
t2_16) lost 0.050 on public, so the test prior is not uniform. Here (Saerens et al. 2002):

1. temperature T on the log-probs, fitted by validation NLL (EM is sensitive to over-confidence);
2. EM on the test questions: pi <- mean_i normalise(q_i * pi), from pi = uniform;
3. shrink: pi_s = lam * pi + (1 - lam) * uniform;
4. decide on the original log-probs + log(pi_s / 0.1) (the temperature only serves the estimate).

``sim`` draws 800-question test-like sets from the validation questions under several priors
(uniform, the EM estimate on the real test set, random Dirichlet), runs the same procedure and
reports the score change against the unadjusted decision for each lam; ``make`` writes
``data/task2_probs/<name>_{public,private}.npz`` and ``data/submissions/<name>.csv``.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import evalkit as E
from .baseline import OUT_DIR, PROBS_DIR, validate

LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)


def norm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def fit_T(L, y):
    Ts = np.linspace(0.5, 2.5, 81)
    nll = [-norm(L / T)[np.arange(len(y)), y].mean() for T in Ts]
    return float(Ts[int(np.argmin(nll))]), float(min(nll))


def em(L, iters=300):
    Q = np.exp(norm(L))
    pi = np.full(Q.shape[1], 1 / Q.shape[1])
    for _ in range(iters):
        P = Q * pi
        P /= P.sum(1, keepdims=True)
        new = P.mean(0)
        if np.abs(new - pi).max() < 1e-7:
            break
        pi = new
    return pi


def em_param(L, deg=2):
    """Marginal-likelihood prior of the form log pi_r = poly(r) (deg 1 or 2): adjacent-rank confusion
    makes the free EM shuffle mass between neighbours; a smooth prior has 1-2 parameters."""
    from scipy.optimize import minimize
    Q = np.exp(norm(L))
    r = (np.arange(Q.shape[1]) - 4.5) / 4.5
    X = np.stack([r ** k for k in range(1, deg + 1)], 1)

    def pi_of(t):
        z = X @ t
        z = np.exp(z - z.max())
        return z / z.sum()

    res = minimize(lambda t: -np.log(Q @ pi_of(t)).sum(), np.zeros(deg), method="Nelder-Mead")
    return pi_of(res.x)


def em_smooth(L):
    pi = em(L)
    sm = np.convolve(np.r_[pi[0], pi, pi[-1]], [0.25, 0.5, 0.25], "valid")
    return sm / sm.sum()


ESTS = {"em": em, "smooth": em_smooth, "lin": lambda L: em_param(L, 1), "quad": lambda L: em_param(L, 2)}


def adjust(L, pi, lam):
    pis = lam * pi + (1 - lam) / len(pi)
    return norm(L) + np.log(pis * len(pi))


def sc(L, y):
    return E.score(E.decide(np.exp(norm(L))), y)


def load(name):
    v = np.load(PROBS_DIR / f"{name}_val.npz")["logp"]
    t = {sp: np.load(PROBS_DIR / f"{name}_{sp}.npz") for sp in ("public", "private")}
    return v, {sp: (z["logp"], list(z["qids"])) for sp, z in t.items()}


def sim(name, n_rep=150, n_q=800):
    Lv, T = load(name)
    y = np.load("data/seq/task2_seq.npz")["val_truth"]
    Tm, nll = fit_T(Lv, y)
    print(f"temperature {Tm:.3f} (val NLL {nll:.4f}; at T=1 {-norm(Lv)[np.arange(len(y)), y].mean():.4f})")
    Lt = np.vstack([T["public"][0], T["private"][0]])
    pi_test = em(Lt / Tm)
    for en, f in ESTS.items():
        print(f"{en:6s} on test (800):", np.round(f(Lt / Tm), 3))
    print("EM public / private:", np.round(em(T["public"][0] / Tm), 3), np.round(em(T["private"][0] / Tm), 3))
    pq = em_param(Lt / Tm, 2)
    by_rank = [np.flatnonzero(y == r) for r in range(10)]
    rng = np.random.default_rng(0)
    priors = {"uniform": lambda: np.full(10, 0.1), "test-EM": lambda: pi_test,
              "test-quad": lambda: pq, "dir(a=2)": lambda: rng.dirichlet(np.full(10, 2.0)),
              "dir(a=8)": lambda: rng.dirichlet(np.full(10, 8.0))}
    for pn, gen in priors.items():
        gains = {(en, lam): [] for en in ESTS for lam in LAMS}
        err = {en: [] for en in ESTS}
        for _ in range(n_rep):
            pt = gen()
            cnt = rng.multinomial(n_q, pt)
            idx = np.concatenate([rng.choice(by_rank[r], c, replace=True) for r, c in enumerate(cnt)])
            L, yy = Lv[idx], y[idx]
            base = sc(L, yy).mean()
            for en, f in ESTS.items():
                pe = f(L / Tm)
                err[en].append(np.abs(pe - cnt / n_q).sum())
                for lam in LAMS[1:]:
                    gains[(en, lam)].append(sc(adjust(L, pe, lam), yy).mean() - base)
        print(f"--- true prior {pn}")
        for en in ESTS:
            print(f"  {en:6s} L1 err {np.mean(err[en]):.3f} | " + "  ".join(
                f"lam {lam}: {np.mean(gains[(en, lam)]):+.4f} (p10 {np.percentile(gains[(en, lam)], 10):+.4f})"
                for lam in LAMS[1:]))


def make(name, lam, out, joint=True, est="em"):
    f = ESTS[est]
    Lv, T = load(name)
    y = np.load("data/seq/task2_seq.npz")["val_truth"]
    Tm, _ = fit_T(Lv, y)
    pis = {}
    if joint:
        pi = f(np.vstack([T["public"][0], T["private"][0]]) / Tm)
        pis = {"public": pi, "private": pi}
    else:
        pis = {sp: f(T[sp][0] / Tm) for sp in T}
    rows = []
    for sp, (L, qids) in T.items():
        La = adjust(L, pis[sp], lam)
        p0, p1 = E.decide(np.exp(norm(L))), E.decide(np.exp(La))
        print(f"{sp}: prior {np.round(pis[sp], 3)} changed {(p0 != p1).sum()} counts {np.bincount(p1, minlength=10)}")
        np.savez(PROBS_DIR / f"{out}_{sp}.npz", logp=La, qids=np.array(qids))
        rows += list(zip(qids, [E.RANKS[i] for i in p1]))
    np.savez(PROBS_DIR / f"{out}_val.npz", logp=Lv)  # validation is uniform: unchanged
    sub = pd.DataFrame(rows, columns=["question_id", "pred_rank"])
    validate(sub)
    sub.to_csv(OUT_DIR / f"{out}.csv", index=False)
    print(f"wrote {OUT_DIR / f'{out}.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sim", "make"])
    ap.add_argument("base")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--name", default="")
    ap.add_argument("--split", action="store_true", help="make: separate public / private priors")
    ap.add_argument("--est", default="em", choices=list(ESTS), help="make: prior estimator")
    a = ap.parse_args()
    if a.cmd == "sim":
        sim(a.base)
    else:
        make(a.base, a.lam, a.name, joint=not a.split, est=a.est)


if __name__ == "__main__":
    main()
