"""Pairwise verifier for the Task 1 added test set (pub2_/priv2_).

For every (query game, candidate) pair, compute features (opening-prefix matches over the player's
own moves and over the full move order, overlap of early own moves, LDA cosines...) and train an
HGB classifier "this game was played by this candidate". Question score:
    w_lda * log_softmax(S_lda / tau) + sum over the question's games of logit(pair).

Data: non-eval training players are split in half. Half A fits the LDA; half B generates
``N_SIM`` simulated folds (600 candidates x 10 games, 400 questions of 1/2/3/5 games, same as
the test) to train the verifier. The two held-out eval folds of ``task1.eval2`` are the score.

    python -m task1.verify2 eval
    python -m task1.verify2 predict --out t1_03 [--emb runs/v2a/emb.npz]   # -> data/submissions/t1_03.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import eval2 as V
from . import evalkit as E
from .fp2 import log_softmax, prefix_len, tokens

N_SIM, SIM_SEED = 8, 7
NOWN = 30
CACHE = Path("data/results/task1v2_verify_cache.npz")

FEATS = ["L_raw", "L_sym", "L_same", "n_L2", "n_L3", "n_L4", "jac_max", "jac_mean", "jac_same_max",
         "cos_mean", "cos_game_max", "cos_game_mean", "q_black", "n_same_col", "q_hd", "L_raw_2nd",
         "Lown_max", "Lown_same_max", "Lfull_max", "n_Lfull4", "n_Lfull8", "jac10_max", "jac10_same_max",
         "n_Lown6"]
EMB_FEATS = ["ecos_mean", "ecos_game_max", "ecos_game_mean", "ecos_game_2nd"]
KG_FEATS = ["kcos_mean", "kcos_game_max", "kcos_game_mean", "kdist_mean", "krank_diff", "krank_z", "kpred_diff",
            "kpred_z"]
SEQ_NPZ = Path("data/seq/task1v2_seq.npz")


class Emb:
    """Row lookup into embed2's emb.npz; Games carry their seq-npz row in meta['erow']."""

    def __init__(self, path):  # "a.npz,b.npz" -> concatenated (normalised) embeddings on common rows
        parts = []
        for q in str(path).split(","):
            z = np.load(q)
            order = np.argsort(z["rows"])
            parts.append((z["rows"][order], z["emb"][order].astype(np.float32)))
        rows = parts[0][0]
        for r, _ in parts[1:]:
            rows = np.intersect1d(rows, r)
        self.rows = rows
        # concatenate (not average): separately trained embedding spaces are not aligned; with unit-norm
        # parts the cosine of the concatenation is the mean of the per-model cosines
        self.emb = np.concatenate([e[np.searchsorted(r, rows)] for r, e in parts], axis=1) / np.sqrt(len(parts))

    def __call__(self, g: E.Games) -> np.ndarray:
        r = g.meta.erow.to_numpy()
        i = np.minimum(np.searchsorted(self.rows, r), len(self.rows) - 1)
        assert (self.rows[i] == r).all(), "rows missing from emb.npz"
        return self.emb[i]


def test_fold2(split: str) -> E.Fold:
    """eval2.test_fold2 plus meta['erow']: seq-npz rows are train games, then pub cand/query, priv cand/query."""
    f = V.test_fold2(split)
    sizes = {(sp, k): len(pd.read_csv(f"data/test/task1/long/{k}_{sp}.csv", usecols=["color"]))
             for sp in ("public", "private") for k in ("candidates2", "queries2")}
    off = int(np.load(SEQ_NPZ)["hd"].shape[0]) - sum(sizes.values())
    for (sp, k), n in sizes.items():
        if sp == split:
            g = f.cand if k == "candidates2" else f.query
            assert len(g.meta) == n
            g.meta["erow"] = off + np.arange(n)
        off += n
    return f


def own_moves(g: E.Games, n=NOWN) -> np.ndarray:
    seq = g.meta[[c for c in g.meta.columns if c[3:].isdigit() and c.startswith("seq")]].to_numpy()
    col = g.meta[[c for c in g.meta.columns if c[3:].isdigit() and c.startswith("col")]].to_numpy()
    own = np.where(g.meta.color.to_numpy() == "B", 1, 2)[:, None]
    mask = col == own
    idx = np.argsort(~mask, axis=1, kind="stable")[:, :n]
    vals = np.take_along_axis(seq, idx, 1).astype(np.int32)
    return np.where(np.take_along_axis(mask, idx, 1), vals, -1)


def full_seq(g: E.Games) -> np.ndarray:
    return g.meta[[c for c in g.meta.columns if c[3:].isdigit() and c.startswith("seq")]].to_numpy().astype(np.int32)


def _per_cand(L, owner, n, how):
    out = np.zeros((len(L), n), np.float32)
    if how == "max":
        out[:] = -1e9
        np.maximum.at(out.T, owner, L.T)
    else:
        np.add.at(out.T, owner, L.T)
        if how == "mean":
            out /= np.bincount(owner, minlength=n)[None, :]
    return out


def _norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def _jac(A, B):
    inter = A @ B.T
    return inter / np.maximum(A.sum(1)[:, None] + B.sum(1)[None, :] - inter, 1)


def _onehot(T, n=362):
    H = np.zeros((len(T), n), np.float32)
    r, c = np.nonzero(T >= 0)
    H[r, T[r, c]] = 1
    return H


def pair_features(f: E.Fold, vc: np.ndarray, vq: np.ndarray, emb: Emb | None = None, kg=None,
                  emb2: Emb | None = None) -> np.ndarray:
    """-> float32 [n_query_games, n_candidates, len(FEATS)]."""
    nc, owner = len(f.cand_ids), f.cand_owner
    pc = lambda L, how="max": _per_cand(np.asarray(L, np.float32), owner, nc, how)
    Tc = tokens(f.cand)
    Lraw = prefix_len(tokens(f.query), Tc).astype(np.float32)
    Lsym = Lraw.copy()
    for s in range(1, 8):
        Lsym = np.maximum(Lsym, prefix_len(tokens(f.query, s), Tc))
    same = (f.query.meta.color.to_numpy()[:, None] == f.cand.meta.color.to_numpy()[None, :])
    jac = _jac(f.query.heat_open.astype(np.float32), f.cand.heat_open.astype(np.float32))
    Oq, Oc = own_moves(f.query), own_moves(f.cand)
    Lown = prefix_len(Oq, Oc).astype(np.float32)
    Lfull = prefix_len(full_seq(f.query), full_seq(f.cand)).astype(np.float32) * same
    jac10 = _jac(_onehot(Oq[:, :10]), _onehot(Oc[:, :10]))
    mu = vc.mean(0)
    gq, gc = _norm(vq - mu), _norm(vc - mu)
    cos_mean = gq @ _norm(V._means(vc - mu, owner, nc)).T
    G = gq @ gc.T
    Lmax = pc(Lraw)
    top_idx = Lraw == Lmax[:, owner]
    ties = pc(top_idx, "sum")
    L2nd = np.where(ties > 1, Lmax, np.maximum(pc(np.where(top_idx, -1, Lraw)), 0))
    qb = (f.query.meta.color.to_numpy() == "B").astype(np.float32)
    nb = np.bincount(owner, weights=(f.cand.meta.color.to_numpy() == "B"), minlength=nc)
    n_same = np.where(qb[:, None] > 0, nb[None, :], np.bincount(owner, minlength=nc)[None, :] - nb[None, :])
    cols = [Lmax, pc(Lsym), pc(Lraw * same), pc(Lraw >= 2, "sum"), pc(Lraw >= 3, "sum"), pc(Lraw >= 4, "sum"),
            pc(jac), pc(jac, "mean"), pc(jac * same), cos_mean, pc(G), pc(G, "mean"),
            np.broadcast_to(qb[:, None], Lmax.shape), n_same,
            np.broadcast_to(f.query.meta.hd.to_numpy()[:, None], Lmax.shape), L2nd,
            pc(Lown), pc(Lown * same), pc(Lfull), pc(Lfull >= 4, "sum"), pc(Lfull >= 8, "sum"),
            pc(jac10), pc(jac10 * same), pc(Lown >= 6, "sum")]
    if emb is not None:
        ec, eq = emb(f.cand), emb(f.query)
        mu = ec.mean(0)
        hq, hc = _norm(eq - mu), _norm(ec - mu)
        H = hq @ hc.T
        Hmax = pc(H)
        is_top = H >= Hmax[:, owner] - 1e-7  # second-best game of each candidate
        cols += [hq @ _norm(V._means(ec - mu, owner, nc)).T, Hmax, pc(H, "mean"),
                 np.maximum(pc(np.where(is_top, -2.0, H)), -2.0)]
    if kg is not None:  # KataGo rank-policy style (task1.kgf1)
        kc, kq = kg(f.cand), kg(f.query)
        mu = kc.mean(0)
        hq, hc = _norm(kq - mu), _norm(kc - mu)
        K = hq @ hc.T
        Mc = V._means(kc, owner, nc)
        dist = ((kq ** 2).sum(1)[:, None] - 2 * kq @ Mc.T + (Mc ** 2).sum(1)[None, :]) / kq.shape[1]
        cols += [hq @ _norm(Mc - mu).T, pc(K), pc(K, "mean"), dist]
        for xc, xq in zip(kg.scalars(f.cand), kg.scalars(f.query)):
            m = np.bincount(owner, weights=xc, minlength=nc) / np.bincount(owner, minlength=nc)
            sd = np.sqrt(np.maximum(np.bincount(owner, weights=xc ** 2, minlength=nc) / np.bincount(owner, minlength=nc)
                                    - m ** 2, 0))
            d = np.abs(xq[:, None] - m[None, :])
            cols += [d, d / (sd[None, :] + 0.1 * xc.std())]
    if REL and emb is not None and kg is not None:
        cols += rel_features(f, owner, nc, same, n_same, H, Hmax, cols[len(FEATS)], K, cols[len(FEATS) + 4],
                             cols[len(FEATS) + 7], ec, eq)
    if emb2 is not None:  # consult 7: a separate block for the strongest embedding (seqagg) instead of 1/4 of a concat
        ec2, eq2 = emb2(f.cand), emb2(f.query)
        mu = ec2.mean(0)
        hq, hc = _norm(eq2 - mu), _norm(ec2 - mu)
        H2 = hq @ hc.T
        H2max = pc(H2)
        is_top = H2 >= H2max[:, owner] - 1e-7
        e2mean = hq @ _norm(V._means(ec2 - mu, owner, nc)).T
        cols += [e2mean, H2max, pc(H2, "mean"), np.maximum(pc(np.where(is_top, -2.0, H2)), -2.0)]
        cols += _zrank(np.asarray(e2mean, np.float32)) + _zrank(np.asarray(H2max, np.float32))
    if EMB3 is not None:  # second KataGo backbone (e.g. kgid_foxpol3) as its own verifier block
        ec3, eq3 = EMB3(f.cand), EMB3(f.query)
        mu = ec3.mean(0)
        hq, hc = _norm(eq3 - mu), _norm(ec3 - mu)
        H3 = hq @ hc.T
        H3max = pc(H3)
        is_top = H3 >= H3max[:, owner] - 1e-7
        e3mean = hq @ _norm(V._means(ec3 - mu, owner, nc)).T
        cols += [e3mean, H3max, pc(H3, "mean"), np.maximum(pc(np.where(is_top, -2.0, H3)), -2.0)]
        cols += _zrank(np.asarray(e3mean, np.float32)) + _zrank(np.asarray(H3max, np.float32))
    if JOS is not None:  # E-141: corner joseki decision points (task1.joseki.Jos)
        cols += JOS.cols(f)
    return np.stack([np.broadcast_to(np.asarray(c, np.float32), Lmax.shape) for c in cols], -1)


EMB3 = None  # set to Emb(...) to add a second backbone block (predict2 --emb3)
JOS = None  # set to task1.joseki.Jos() to add the joseki block (predict2 --jos)
REL = False  # Fable A/B (11-14): relative (rank among the 600), same-colour and question-level features
# groups rel_features can add when REL; H1 (11-14, v3bdev, 0.628 base): rank +0.008 (4/4 folds),
# same -0.003, scal -0.002, question -0.031 (one value per question, summed n times) -> default rank only
REL_GROUPS = ("rank",)


def _zrank(S):
    """Per query row: z-score over candidates and the fraction of candidates scoring higher."""
    z = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)
    return [z, np.argsort(np.argsort(-S, 1), 1) / S.shape[1]]


def rel_features(f, owner, nc, same, n_same, H, Hmax, ecos_mean, K, kcos_mean, dist, ec, eq):
    pc = lambda L, how="max": _per_cand(np.asarray(L, np.float32), owner, nc, how)
    cols, G = [], REL_GROUPS
    if "rank" in G:
        for S in (ecos_mean, Hmax, kcos_mean, -dist):
            cols += _zrank(np.asarray(S, np.float32))
    if "same" in G:
        cols += [np.maximum(pc(np.where(same, H, -2.0)), -2.0), np.maximum(pc(np.where(same, K, -2.0)), -2.0),
                 pc(np.where(same, H, 0.0), "sum") / np.maximum(n_same, 1)]
    if "question" in G:
        cols += _question_cols(f, owner, nc, ec, eq)
    if "scal" in G:
        cols += _scal_cols(f, owner, nc)
    return cols


def _question_cols(f, owner, nc, ec, eq):
    nq = len(f.question_ids)  # question level: mean query embedding vs candidate mean, broadcast to the rows
    mu = ec.mean(0)
    Q = _norm(V._means(eq - mu, f.query_owner, nq)) @ _norm(V._means(ec - mu, owner, nc)).T
    return [Q[f.query_owner]] + _zrank(Q[f.query_owner])


def _scal_cols(f, owner, nc):
    cols = []
    from common.features import SCALAR_NAMES
    ix = {k: SCALAR_NAMES.index(k) for k in ("n_total", "last_is_own", "stones_own_end", "stones_opp_end")}
    sc, sq = f.cand.scal, f.query.scal  # what the 256-move embedding cannot see: game length, ending
    cnt = np.bincount(owner, minlength=nc)
    margin = lambda x: x[:, ix["stones_own_end"]] - x[:, ix["stones_opp_end"]]
    for xc, xq in ((sc[:, ix["n_total"]], sq[:, ix["n_total"]]), (margin(sc), margin(sq))):
        m = np.bincount(owner, weights=xc, minlength=nc) / cnt
        sd = np.sqrt(np.maximum(np.bincount(owner, weights=xc ** 2, minlength=nc) / cnt - m ** 2, 0))
        cols.append(np.abs(xq[:, None] - m[None, :]) / (sd[None, :] + 0.1 * xc.std() + 1e-6))
    li = ix["last_is_own"]
    lo = np.bincount(owner, weights=sc[:, li], minlength=nc) / cnt
    cols.append(np.where(sq[:, li:li + 1] > 0.5, lo[None, :], 1 - lo[None, :]))
    return cols


def labels(f: E.Fold) -> np.ndarray:
    y = np.zeros((len(f.query_owner), len(f.cand_ids)), bool)
    y[np.arange(len(y)), f.truth[f.query_owner]] = True
    return y


def sample_pairs(X, y, neg_per_pos, rng):
    Xf, yf = X.reshape(-1, X.shape[-1]), y.ravel()
    pos = np.flatnonzero(yf)
    neg = rng.choice(np.flatnonzero(~yf), min(len(pos) * neg_per_pos, int((~yf).sum())), replace=False)
    idx = np.concatenate([pos, neg])
    return Xf[idx], yf[idx]


def fit_hgb(X, y, seed=0, **kw):
    p = dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0)
    p.update(kw)
    return HistGradientBoostingClassifier(random_state=seed, **p).fit(X, y)


def game_logits(clf, X):
    return clf.decision_function(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2])


def question_scores(f, logit, S_lda, tau, w_lda, S_emb=None, w_emb=0.0, tau_e=0.05, per_n=False):
    """per_n: the verifier logit is a sum over the question's games, so scale the embedding weight by that count."""
    out = np.zeros((len(f.question_ids), logit.shape[1]))
    np.add.at(out, f.query_owner, logit)
    if w_emb and S_emb is not None:
        w = w_emb * np.bincount(f.query_owner, minlength=len(out))[:, None] if per_n else w_emb
        out = out + w * log_softmax(S_emb, tau_e)
    return out + (w_lda * log_softmax(S_lda, tau) if w_lda else 0)


def emb_scores(f, emb):
    return V.scores(f, emb(f.cand), emb(f.query), "mean")


def halves(g: E.Games, split: dict):
    """Non-eval players -> (half A set: fits LDA / embedding, half B array: verifier folds, rng)."""
    rng = np.random.default_rng(SIM_SEED)
    rest = np.array(sorted(set(g.meta.player_id) - set(split["eval_players"])))
    rng.shuffle(rest)
    return set(rest[: len(rest) // 2]), rest[len(rest) // 2:], rng


def setup():
    """-> (lda model, sim folds, eval folds); LDA fit on half A of the non-eval players."""
    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    split = V.get_split(g)
    half_a, half_b, rng = halves(g, split)
    model = V.fit_lda(g.take(np.flatnonzero(g.meta.player_id.isin(half_a).to_numpy())))
    counts = g.meta.player_id.value_counts()
    elig_b = np.array([p for p in half_b if counts[p] >= V.MIN_GAMES])
    sim = []
    for k in range(N_SIM):
        sub = rng.choice(elig_b, V.POOL, replace=False)
        gb = g.take(np.flatnonzero(g.meta.player_id.isin(set(sub)).to_numpy()))
        sp = V.make_split(gb, seed=1000 + k, n_folds=1)
        sim.append(E.build_fold(gb, sp["folds"][0]))
    evals = [E.build_fold(g, fd) for fd in split["folds"]]
    print(f"half A {len(half_a)} players, half B eligible {len(elig_b)}; sim folds {len(sim)}", flush=True)
    return model, sim, evals


def featurize(model, folds, emb=None, kg=None, emb2=None):
    return [pair_features(f, model(f.cand), model(f.query), emb, kg, emb2) for f in folds]


def run_eval(neg_per_pos=60, emb_path=None):
    emb = Emb(emb_path) if emb_path else None
    model, sim, evals = setup()
    Xs, Xe = featurize(model, sim, emb), featurize(model, evals, emb)
    S_lda = [V.scores(f, model(f.cand), model(f.query), "mean") for f in evals]
    S_emb = [emb_scores(f, emb) if emb else None for f in evals]
    names = FEATS + (EMB_FEATS if emb else [])
    if emb:
        res = [V.report(S, f) for S, f in zip(S_emb, evals)]
        print("embedding alone", {k: round(np.mean([r[k] for r in res]), 4) for k in res[0]}, flush=True)
    rng = np.random.default_rng(0)
    parts = [sample_pairs(X, labels(f), neg_per_pos, rng) for X, f in zip(Xs, sim)]
    Xtr, ytr = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    print("train pairs", Xtr.shape, "pos", ytr.sum(), flush=True)
    clf = fit_hgb(Xtr, ytr)
    logits = [game_logits(clf, X) for X in Xe]
    np.savez("data/results/task1v2_eval_logits.npz",
             **{f"{k}{i}": v for i, f in enumerate(evals) for k, v in
                (("logit", logits[i]), ("S", S_lda[i]), ("truth", f.truth), ("owner", f.query_owner),
                 ("sizes", f.sizes))})
    rows = []
    for tau in (0.05, 0.1, 0.2):
        for w in (0, 0.25, 0.5, 1.0):
            for we in ((0, 0.25, 0.5, 1.0) if emb else (0,)):
                res = [V.report(question_scores(f, logits[i], S_lda[i], tau, w, S_emb[i], we), f)
                       for i, f in enumerate(evals)]
                rows.append({"tau": tau, "w_lda": w, "w_emb": we, **{k: np.mean([r[k] for r in res]) for k in res[0]},
                             "f0": res[0]["score"], "f1": res[1]["score"]})
    df = pd.DataFrame(rows).drop_duplicates(subset=["w_lda", "w_emb", "score"])
    with pd.option_context("display.width", 220, "display.precision", 4):
        print(df.sort_values("score", ascending=False).head(15))
    # quick drop-group ablation
    for name, drop in {"no_lda": ["cos_mean", "cos_game_max", "cos_game_mean"],
                       "no_seq": FEATS[16:24], "no_emb": EMB_FEATS}.items():
        keep = [i for i, n in enumerate(names) if n not in drop]
        if len(keep) == len(names):
            continue
        c2 = fit_hgb(Xtr[:, keep], ytr)
        res = [V.report(question_scores(f, game_logits(c2, Xe[i][..., keep]), S_lda[i], 0.1, 0), f)
               for i, f in enumerate(evals)]
        print(name, {k: round(np.mean([r[k] for r in res]), 4) for k in res[0]}, flush=True)


def eval_sims(g, split, f_idx, n_sim):
    """Simulated folds drawn from one eval fold's 600 players (new targets / games per seed)."""
    players = set(split["folds"][f_idx]["candidates"])
    gf = g.take(np.flatnonzero(g.meta.player_id.isin(players).to_numpy()))
    return [E.build_fold(gf, V.make_split(gf, seed=5000 + 100 * f_idx + k, n_folds=1)["folds"][0])
            for k in range(n_sim)]


def run_evalx(emb_path, n_sim=8, neg_per_pos=60, use_kg=False):
    """Verifier trained on sims from the other eval fold (embedding may then use every non-eval player)."""
    emb = Emb(emb_path)
    kg = load_kg() if use_kg else None
    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    split = V.get_split(g)
    half_a, _, _ = halves(g, split)
    model = V.fit_lda(g.take(np.flatnonzero(g.meta.player_id.isin(half_a).to_numpy())))
    evals = [E.build_fold(g, fd) for fd in split["folds"]]
    res = []
    for i, f in enumerate(evals):
        sims = eval_sims(g, split, 1 - i, n_sim)
        rng = np.random.default_rng(0)
        parts = [sample_pairs(X, labels(s), neg_per_pos, rng) for X, s in zip(featurize(model, sims, emb, kg), sims)]
        clf = fit_hgb(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
        logit = game_logits(clf, pair_features(f, model(f.cand), model(f.query), emb, kg))
        res.append(V.report(question_scores(f, logit, None, 0.1, 0), f))
        print(f"fold{i}", {k: round(v, 4) for k, v in res[-1].items()}, flush=True)
    print("mean", {k: round(np.mean([r[k] for r in res]), 4) for k in res[0]})


def run_predict(out: str, tau: float, w_lda: float, neg_per_pos=60, emb_path=None, w_emb=0.0):
    emb = Emb(emb_path) if emb_path else None
    model, sim, evals = setup()
    folds = sim + evals
    rng = np.random.default_rng(0)
    parts = [sample_pairs(X, labels(f), neg_per_pos, rng) for X, f in zip(featurize(model, folds, emb), folds)]
    clf = fit_hgb(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
    rows, dump = [], {}
    for split in ("public", "private"):
        f = test_fold2(split)
        vc, vq = model(f.cand), model(f.query)
        S = question_scores(f, game_logits(clf, pair_features(f, vc, vq, emb)), V.scores(f, vc, vq, "mean"), tau,
                            w_lda, emb_scores(f, emb) if emb else None, w_emb)
        dump[split] = S
        top = E.top5(S)
        print(split, "distinct top-1", len(set(top[:, 0])), "of", len(top), flush=True)
        for q, t in zip(f.question_ids, top):
            rows.append([q] + [f.cand_ids[i] for i in t])
    np.savez(f"data/results/task1v2_S_{out}.npz", **dump)
    sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
    p = Path(f"data/submissions/half/{out}_new.csv")
    p.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(p, index=False)
    print("wrote", p, len(sub))
    merge_upload(sub, Path(f"data/submissions/{out}.csv"))


def load_kg():
    from .kgf1 import KG
    return KG()


def run_predict2(out: str, emb_train: str, emb_test: str, n_sim=8, neg_per_pos=60, use_kg=False,
                 fuse: str = "", w_fuse: float = 0.0, tau_fuse: float = 0.05, emb2: str = "", per_n=False, n_avg=1,
                 o2o_tau=0.0, o2o_min_games=1):
    """Verifier trained on sims of both eval folds with emb_train (eval players unseen by it); test scored
    with emb_test (e.g. an embedding trained on every training player)."""
    et, es = Emb(emb_train), Emb(emb_test)
    ef = Emb(fuse) if fuse and w_fuse else None  # question-level fusion: + w * log_softmax(S_fuse / tau)
    e2 = Emb(emb2) if emb2 else None  # consult 7: separate verifier block (same embedding for sims and test)
    kg = load_kg() if use_kg else None
    g = V.load_train()
    g.meta["erow"] = np.arange(len(g.meta))
    split = V.get_split(g)
    half_a, _, _ = halves(g, split)
    model = V.fit_lda(g.take(np.flatnonzero(g.meta.player_id.isin(half_a).to_numpy())))
    if kg is None:
        sims = eval_sims(g, split, 0, n_sim) + eval_sims(g, split, 1, n_sim)
    else:  # only eval players whose games kfl0 scored, like every test game (kfl0 / kfl1 features differ)
        p0 = set(np.load("data/kg1/t1kgx_part0.npz")["erow"].tolist())
        ev = g.meta[g.meta.player_id.isin(set(split["eval_players"]))]
        frac = ev.erow.isin(p0).groupby(ev.player_id).mean()
        gf = g.take(np.flatnonzero(g.meta.player_id.isin(set(frac[frac == 1].index)).to_numpy()))
        sims = [E.build_fold(gf, V.make_split(gf, seed=6000 + k, n_folds=1)["folds"][0]) for k in range(2 * n_sim)]
        print(f"KataGo: sims from {int((frac == 1).sum())} kfl0-scored eval players", flush=True)
    Xs = featurize(model, sims, et, kg, e2)
    clfs = []  # E-130: n_avg HGBs (pair-sampling rng k, random_state k), logits averaged like hgbfix; k=0 is the old single model
    for k in range(n_avg):
        rng = np.random.default_rng(k)
        parts = [sample_pairs(X, labels(s), neg_per_pos, rng) for X, s in zip(Xs, sims)]
        clfs.append(fit_hgb(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), seed=k))
    rows, dump = [], {}
    for sp in ("public", "private"):
        f = test_fold2(sp)
        Xt = pair_features(f, model(f.cand), model(f.query), es, kg, e2)
        S = question_scores(f, sum(game_logits(c, Xt) for c in clfs) / len(clfs), None, 0.1, 0,
                            S_emb=emb_scores(f, ef) if ef is not None else None, w_emb=w_fuse, tau_e=tau_fuse, per_n=per_n)
        dump[sp] = S
        if o2o_tau:  # E-133 / consult 10: Sinkhorn with dummy rows; o2o_min_games=2 leaves 1-game questions untouched
            from .onetoone import sink
            assert S.shape[0] < S.shape[1], S.shape
            m = f.sizes >= o2o_min_games
            S_new = S.astype(np.float64).copy()
            S_new[m] = sink(S_new[m], o2o_tau, 0)
            changed = int((S_new[m].argmax(1) != S[m].argmax(1)).sum())
            print(sp, f"o2o (min_games={o2o_min_games}, n={int(m.sum())}): changed {changed} top-1", flush=True)
            S = S_new
            dump[sp + "_o2o"] = S
        top = E.top5(S)
        print(sp, "distinct top-1", len(set(top[:, 0])), "of", len(top), flush=True)
        rows += [[q] + [f.cand_ids[i] for i in t] for q, t in zip(f.question_ids, top)]
    np.savez(f"data/results/task1v2_S_{out}.npz", **dump)
    sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
    p = Path(f"data/submissions/half/{out}_new.csv")
    sub.to_csv(p, index=False)
    print("wrote", p, len(sub))
    merge_upload(sub, Path(f"data/submissions/{out}.csv"))


OLD_HALF = Path("data/submissions/task1_fuse_final3_a0.5.csv")  # pub_/priv_ 800 rows (old public 1.0)
TEST_DIR = Path("data/test/task1/v2/tests")


def merge_upload(new: pd.DataFrame, out: Path):
    """Old 800 + new 800 -> 1600-row upload file in sample_submission order, with format checks."""
    s = pd.read_csv(TEST_DIR / "sample_submission_player_v2.csv")
    sub = pd.concat([pd.read_csv(OLD_HALF), new]).set_index("question_id")
    assert set(sub.index) == set(s.question_id) and sub.index.is_unique
    sub = sub.loc[s.question_id].reset_index()
    assert list(sub.columns) == list(s.columns)
    c = sub.columns[1:]
    assert (sub[c].nunique(axis=1) == 5).all()
    pre = sub.question_id.str.rsplit("_q_", n=1).str[0]
    assert all((sub[k].str.rsplit("_p_", n=1).str[0] == pre).all() for k in c)
    ids = set()
    for f in ("candidates_public", "candidates_private", "candidates2_public", "candidates2_private"):
        ids |= set(pd.read_csv(TEST_DIR / f"player_identification_{f}.csv", usecols=["player_id"]).player_id)
    assert set(sub[c].values.ravel()) <= ids
    sub.to_csv(out, index=False)
    print("upload file", out, len(sub), "(format checks passed)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "evalx", "predict", "predict2"])
    ap.add_argument("--out", default="verify")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--w_lda", type=float, default=0.0)
    ap.add_argument("--emb")
    ap.add_argument("--emb_train", help="predict2: embedding for the eval-player sims")
    ap.add_argument("--kg", action="store_true", help="evalx/predict2: add KataGo rank-policy features (task1.kgf1)")
    ap.add_argument("--w_emb", type=float, default=0.0)
    ap.add_argument("--rel", action="store_true", help="predict2: add relative (rank among candidates) features")
    ap.add_argument("--fuse", default="", help="predict2: test-side embedding fused at question level (e.g. kgidf)")
    ap.add_argument("--w_fuse", type=float, default=0.0)
    ap.add_argument("--tau_fuse", type=float, default=0.05)
    ap.add_argument("--emb2", default="", help="predict2: own verifier feature block for this embedding (seqagg)")
    ap.add_argument("--emb3", default="", help="predict2: separate verifier feature block for a second backbone")
    ap.add_argument("--per_n", action="store_true", help="predict2: fusion weight x number of query games")
    ap.add_argument("--o2o_tau", type=float, default=0.0, help="predict2: one-to-one Sinkhorn temperature (E-133: 0.5; 0 = off)")
    ap.add_argument("--o2o_min_games", type=int, default=1, help="predict2: apply o2o only to questions with >= this many games (consult 10: 2)")
    ap.add_argument("--jos", action="store_true", help="predict2: add the corner joseki block (E-141)")
    ap.add_argument("--n_avg", type=int, default=1, help="predict2: average this many HGB seeds (E-130: 5)")
    a = ap.parse_args()
    if a.cmd == "evalx":
        run_evalx(a.emb, use_kg=a.kg)
    elif a.cmd == "predict2":
        REL = a.rel
        if a.emb3:
            EMB3 = Emb(a.emb3)
        if a.jos:
            from .joseki import Jos
            JOS = Jos()
        run_predict2(a.out, a.emb_train, a.emb, use_kg=a.kg, fuse=a.fuse, w_fuse=a.w_fuse, tau_fuse=a.tau_fuse, emb2=a.emb2, per_n=a.per_n, n_avg=a.n_avg, o2o_tau=a.o2o_tau, o2o_min_games=a.o2o_min_games)
    elif a.cmd == "eval":
        run_eval(emb_path=a.emb)
    else:
        run_predict(a.out, a.tau, a.w_lda, emb_path=a.emb, w_emb=a.w_emb)
