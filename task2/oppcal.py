"""Opponent fingerprint as a two-component mixture (true identity / false match), with the precision of each
match category set per data set: P(matched rank m | target t) = pi_c * M_h(m|t) + (1 - pi_c) * F_h(m|t).
M_h, F_h come from training games (non-val); pi_c = f * recall_c / observed_c with f the share of opponents who are
training players, estimated per data set (val, public, private) from the category rates.
Validation uses the index of non-val players; the test files use the index of all training players."""
import sys; sys.path.insert(0, '.')
from pathlib import Path
import numpy as np, pandas as pd, collections
from task2 import evalkit as E
FD = Path(sys.argv[1]); BASE = sys.argv[2]; F_CHECK = float(sys.argv[3]); OUT = sys.argv[4]; USE_NAME = sys.argv[5]
KS = (10, 8, 6, 5, 4)
np.set_printoptions(linewidth=220, suppress=True, precision=3)
RI = {r: i for i, r in enumerate(E.RANKS)}
oc = [f"open{i}" for i in range(10)]
own = pd.concat([pd.read_parquet(Path("data/features") / f"train_{r}.parquet", columns=["player_id", "game_id", "color", "rank", "hd"] + oc) for r in E.RANKS], ignore_index=True)
opp = pd.concat([pd.read_parquet(FD / f"train_{r}.parquet", columns=["player_id", "game_id", "color"] + oc) for r in E.RANKS], ignore_index=True)
assert (own.game_id.values == opp.game_id.values).all()
g = E.load_train(); split = E.get_split(g); qs = split["questions"]
val = set(split["val_players"])
prank = dict(zip(own.player_id, own["rank"].map(RI)))
O = own[oc].to_numpy(); col = own.color.to_numpy(); pid = own.player_id.to_numpy(); hd = own.hd.to_numpy()
OO = opp[oc].to_numpy(); ocol = opp.color.to_numpy(); isval = own.player_id.isin(val).to_numpy()
def build(mask):
    ix = {K: collections.defaultdict(collections.Counter) for K in KS}
    for i in np.flatnonzero(mask & (hd <= 1)):
        for K in KS:
            if O[i, K - 1] >= 0: ix[K][(col[i], O[i, :K].tobytes())][pid[i]] += 1
    return ix
KEEP = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0  # <1: drop a share of index players to simulate a lower f on val
_pl = np.array(sorted(set(pid[~isval]))); _kept = set(np.random.default_rng(1).permutation(_pl)[:int(len(_pl) * KEEP)])
inidx = ~isval & np.array([p in _kept for p in pid])
idx = build(inidx); idx_all = build(np.ones(len(own), bool)) if KEEP == 1.0 else None

CATS = ["U6", "U3", "U2", "U1a", "U1b", "U1c", "Mhi", "M", "none"]; CI = {c: i for i, c in enumerate(CATS)}; NC = len(CATS)
def match(o, c, ix, drop=None, dec=None):
    """-> (category index, matched rank or -1, matched player)"""
    for K in KS:
        if o[K - 1] < 0: continue
        m = ix[K].get((c, o[:K].tobytes()))
        if not m: continue
        if drop is not None and drop in m: m = {p: n for p, n in m.items() if p != drop}
        elif dec is not None and dec in m: m = {p: n - (p == dec) for p, n in m.items() if n - (p == dec) > 0}
        if not m: continue
        top = max(m, key=m.get); cnt = m[top]; nc = len(m)
        if nc == 1: cat = "U6" if cnt >= 6 else "U3" if cnt >= 3 else "U2" if cnt == 2 else ("U1a" if K >= 8 else "U1b" if K == 6 else "U1c")
        else: cat = "Mhi" if (cnt / sum(m.values()) >= 0.8 and cnt >= 3) else "M"
        return CI[cat], prank[top], top
    return CI["none"], -1, None
def rates(c): return np.bincount(c, minlength=NC) / len(c)
def hgroup(h, tcol): return np.where(h == 0, 0, np.where(tcol == "B", 1, 2))

rng = np.random.default_rng(0)
def probe(ix, mask, name):
    """recall of each category for a player known to be in the index / fire rate when the player is absent"""
    pr = rng.choice(np.flatnonzero(mask & (hd <= 1)), 60000, replace=False)
    pres = [match(O[i], col[i], ix, dec=pid[i]) for i in pr]; absn = [match(O[i], col[i], ix, drop=pid[i]) for i in pr]
    P = rates(np.array([c for c, _, _ in pres])); A0 = rates(np.array([c for c, _, _ in absn]))
    Rc = np.array([np.mean([(c == k and t == pid[i]) for (c, _, t), i in zip(pres, pr)]) for k in range(NC)])
    print(f"[{name}] present", P); print(f"[{name}] correct", Rc); print(f"[{name}] absent ", A0)
    return P, A0, Rc
def f_ls(Oobs, P, A0): x = P - A0; return float(((Oobs - A0) * x).sum() / (x * x).sum())
def prec(f, Rc, Oobs): return np.clip(f * Rc / np.maximum(Oobs, 1e-9), 0, 0.98)
print("cats", CATS)
P, A0, Rc = probe(idx, inidx, "non-val index")

# training games: tables
tr = rng.choice(np.flatnonzero(~isval & (hd <= 1)), 500000, replace=False)
mt = [match(OO[i], ocol[i], idx, drop=pid[i]) for i in tr]
tc = np.array([c for c, _, _ in mt]); tm = np.array([m for _, m, _ in mt]); tt = np.array([prank[p] for p in pid[tr]]); th = hgroup(hd[tr], col[tr])
Otr = rates(tc); ftr = f_ls(Otr, P, A0); pitr = prec(ftr, Rc, Otr)
print("train obs  ", Otr, " f_train", round(ftr, 3)); print("train prec ", pitr)
def tab(mask, alpha):
    C = np.zeros((3, 10, 10)); np.add.at(C, (th[mask], tt[mask], tm[mask]), 1)
    T0 = (C[0] + 0.5) / (C[0] + 0.5).sum(1, keepdims=True)
    return np.stack([T0] + [(C[h] + alpha * T0) / (C[h] + alpha * T0).sum(1, keepdims=True) for h in (1, 2)])
hpm = (tc == CI["U6"]) | (tc == CI["U3"]); fm = tc == CI["M"]
Thp = tab(hpm, 30.0); TF = tab(fm, 5.0)
p1 = ftr * (Rc[CI["U6"]] + Rc[CI["U3"]]) / (Otr[CI["U6"]] + Otr[CI["U3"]]); p2 = pitr[CI["M"]]
def norm(T): T = np.clip(T, 1e-3, None); return T / T.sum(2, keepdims=True)
Mh = norm(((1 - p2) * Thp - (1 - p1) * TF) / (p1 - p2)); Fh = norm((p1 * TF - p2 * Thp) / (p1 - p2))
print("false-match table F (HD0) diag", np.diag(Fh[0]), " true table M diag", np.diag(Mh[0]))

def evidence(c, m, h, owner, nq, pi, use):
    A = np.zeros((nq, 10)); s = np.isin(c, [CI[k] for k in use])
    v = np.log(pi[c[s]][:, None] * Mh[h[s], :, m[s]] + (1 - pi[c[s]][:, None]) * Fh[h[s], :, m[s]]); v -= v.mean(1, keepdims=True)
    np.add.at(A, owner[s], v); return A

# validation
key = pd.Series(np.arange(len(opp)), index=pd.MultiIndex.from_frame(opp[["player_id", "game_id"]]))
rows = key.loc[[(q["player_id"], x) for q in qs for x in q["games"]]].to_numpy()
owner = np.repeat(np.arange(len(qs)), [q["n"] for q in qs]); truth = np.array([RI[q["rank"]] for q in qs]); nq_ = np.array([q["n"] for q in qs])
vmt = [match(OO[i], ocol[i], idx) for i in rows]; vc = np.array([c for c, _, _ in vmt]); vm = np.array([m for _, m, _ in vmt]); vh = hgroup(hd[rows], col[rows])
Ov = rates(vc); fv = f_ls(Ov, P, A0); piv = prec(fv, Rc, Ov)
print("\nval obs    ", Ov, " f_val", round(fv, 3)); print("val prec   ", piv)
L = np.load(f"data/task2_probs/{BASE}_val.npz")["logp"]
def sc(LL): return E.score(E.decide(np.exp(LL)), truth).mean()
def nll(LL): Z = LL - np.logaddexp.reduce(LL, 1, keepdims=True); return -Z[np.arange(len(truth)), truth].mean()
print(f"\nval base {sc(L):.4f} nll {nll(L):.4f}")
USES = {"hp": ["U6", "U3", "Mhi"], "unique": ["U6", "U3", "U2", "U1a", "U1b", "U1c", "Mhi"], "all": CATS[:-1]}
WG = (0.3, 0.5, 0.7, 1.0)
for name, use in USES.items():
    for lab, f in (("val f", fv), (f"f={F_CHECK} (under)", F_CHECK), ("f=1.0 (over)", 1.0)):
        A = evidence(vc, vm, vh, owner, len(qs), prec(f, Rc, Ov), use)
        print(f"{name:7s} {lab:16s} " + " ".join(f"w={w}:{sc(L + w * A):.4f}/{nll(L + w * A):.3f}" for w in WG))
USE = USES[USE_NAME]; Av = evidence(vc, vm, vh, owner, len(qs), piv, USE)
ws = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]; res = []
for rep in range(20):
    half = np.zeros(len(qs), bool); half[rng.permutation(len(qs))[:len(qs) // 2]] = True
    for a, b in ((half, ~half), (~half, half)):
        best = max(ws, key=lambda w: E.score(E.decide(np.exp((L + w * Av)[a])), truth[a]).mean())
        res.append((best, E.score(E.decide(np.exp(L[b])), truth[b]).mean(), E.score(E.decide(np.exp((L + best * Av)[b])), truth[b]).mean()))
res = np.array(res); W = float(np.round(np.median(res[:, 0]), 1))
print(f"[{USE_NAME}] split-half: chosen w median {W} mean {res[:, 0].mean():.2f}; held-out gain {(res[:, 2] - res[:, 1]).mean():+.4f} +- {(res[:, 2] - res[:, 1]).std():.4f}")
s0 = E.score(E.decide(np.exp(L)), truth); s1 = E.score(E.decide(np.exp(L + W * Av)), truth)
print(f"[{USE_NAME}] w={W}: {s0.mean():.4f} -> {s1.mean():.4f}; by N " + " ".join(f"{n}:{(s1 - s0)[nq_ == n].mean():+.4f}" for n in (5, 10, 15, 20)))
print("  by rank " + " ".join(f"{E.RANKS[t]}={(s1 - s0)[truth == t].mean():+.3f}" for t in range(10)))

if KEEP < 1.0: sys.exit(0)
# test: index of all training players, precision from each file's own category rates
Pa, Aa, Rca = probe(idx_all, np.ones(len(own), bool), "all index")
out = []
old = pd.read_csv(f"data/submissions/{BASE}_opp.csv").set_index("question_id").pred_rank
for sp in ("public", "private"):
    d = pd.read_parquet(FD / f"opp_{sp}.parquet")
    raw = pd.read_csv(f"data/test/task2/tests/rank_prediction_test_{sp}.csv", dtype=str, usecols=["question_id", "color_1"]).set_index("question_id").color_1
    flip = (d.color.values != d.player_id.map(raw).values).mean(); assert flip > 0.99, flip
    tcol = np.where(d.color.values == "B", "W", "B")
    mm = [match(o, c, idx_all) for o, c in zip(d[oc].to_numpy(), d.color.to_numpy())]
    c = np.array([x for x, _, _ in mm]); m = np.array([x for _, x, _ in mm]); h = hgroup(d.hd.to_numpy(), tcol)
    Ot = rates(c); ft = f_ls(Ot, Pa, Aa); pit = prec(ft, Rca, Ot)
    print(f"\n{sp} obs ", Ot, f" f = {ft:.3f}"); print(f"{sp} prec", pit)
    z = np.load(f"data/task2_probs/{BASE}_{sp}.npz"); Lt = z["logp"]; qids = list(z["qids"]); pos = {q: i for i, q in enumerate(qids)}
    ow = d.player_id.map(pos).to_numpy(); At = evidence(c, m, h, ow, len(qids), pit, USE)
    p0 = E.decide(np.exp(Lt)); pn = E.decide(np.exp(Lt + W * At)); po = np.array([RI[old[q]] for q in qids])
    print(f"{sp}: new differs from no-fingerprint {int((p0 != pn).sum())}, from current upload {int((po != pn).sum())}; current upload differs from no-fingerprint {int((po != p0).sum())}; "
          f"new and current move the same question the same way {int(((pn != p0) & (pn == po)).sum())}, opposite ways {int(((pn != p0) & (po != p0) & (pn != po)).sum())}; max |shift| new {np.abs(pn - p0).max()} current {np.abs(po - p0).max()}")
    out += list(zip(qids, [E.RANKS[i] for i in pn]))
sub = pd.DataFrame(out, columns=["question_id", "pred_rank"])
from task2.baseline import validate; validate(sub)
sub.to_csv(OUT, index=False); print("wrote", OUT, "w =", W, "cats", USE)
