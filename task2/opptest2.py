"""Opponent fingerprint (exact own-opening match of the opponent side) as a rank signal on val questions."""
import sys; sys.path.insert(0, '.')
from pathlib import Path
import numpy as np, pandas as pd, collections, json
from task2 import evalkit as E
FD = Path(sys.argv[1]); KS = tuple(int(x) for x in sys.argv[2].split(",")); MAXM = int(sys.argv[3]); BASE = sys.argv[4]
RI = {r: i for i, r in enumerate(E.RANKS)}
oc = [f"open{i}" for i in range(10)]
own = pd.concat([pd.read_parquet(Path("data/features") / f"train_{r}.parquet", columns=["player_id", "game_id", "color", "rank", "hd"] + oc) for r in E.RANKS], ignore_index=True)
opp = pd.concat([pd.read_parquet(FD / f"train_{r}.parquet", columns=["player_id", "game_id", "color"] + oc) for r in E.RANKS], ignore_index=True)
assert (own.game_id.values == opp.game_id.values).all()
g = E.load_train(); split = E.get_split(g); qs = split["questions"]
val = set(split["val_players"])
prank = dict(zip(own.player_id, own["rank"].map(RI)))

def index(mask):
    O = own[oc].to_numpy(); col = own.color.to_numpy(); pid = own.player_id.to_numpy()
    idx = {K: collections.defaultdict(set) for K in KS}
    for i in np.flatnonzero(mask & (own.hd.to_numpy() <= 1)):
        for K in KS:
            if O[i, K - 1] >= 0: idx[K][(col[i], O[i, :K].tobytes())].add(pid[i])
    return idx

def matches(idx, O, col):
    """per game -> (K level 0/1/2, matched rank) or (-1,-1)"""
    lev = np.full(len(O), -1); mr = np.full(len(O), -1)
    for j, (o, c) in enumerate(zip(O, col)):
        for li, K in enumerate(KS):
            if o[K - 1] < 0: continue
            m = idx[K].get((c, o[:K].tobytes()))
            if m and len(m) <= MAXM:
                lev[j] = li; mr[j] = collections.Counter(prank[p] for p in m).most_common(1)[0][0]; break
    return lev, mr

idx_val = index(~own.player_id.isin(val).to_numpy())
key = pd.Series(np.arange(len(opp)), index=pd.MultiIndex.from_frame(opp[["player_id", "game_id"]]))
rows = key.loc[[(q["player_id"], x) for q in qs for x in q["games"]]].to_numpy()
owner = np.repeat(np.arange(len(qs)), [q["n"] for q in qs])
lev, mr = matches(idx_val, opp[oc].to_numpy()[rows], opp.color.to_numpy()[rows])
truth = np.array([RI[q["rank"]] for q in qs])
s = np.load("data/seq/task2_seq.npz"); assert (s["val_truth"] == truth).all(), "order mismatch"
L = np.load(f"data/task2_probs/{BASE}_val.npz")["logp"]
print("games matched per level", [(lev == l).mean().round(3) for l in range(len(KS))], "questions with >=1 match", (np.bincount(owner, weights=lev >= 0) > 0).mean().round(3))
def table(qmask):
    T = np.ones((len(KS), 10, 10))  # [level, matched, target] + smoothing
    for l, m, t in zip(lev, mr, truth[owner]):
        pass
    gm = qmask[owner] & (lev >= 0)
    np.add.at(T, (lev[gm], mr[gm], truth[owner][gm]), 1)
    T = T / T.sum(2, keepdims=True)
    return np.log(T * 10)  # log likelihood ratio vs uniform prior
def apply(T, w):
    A = np.zeros((len(qs), 10)); gm = lev >= 0
    np.add.at(A, owner[gm], T[lev[gm], mr[gm]])
    return L + w * A
def sc(LL, m): return E.score(E.decide(np.exp(LL[m])), truth[m]).mean()
import os; BAL = os.environ.get("BAL") == "1"
def balance(LL, it=200):
    """Sinkhorn: rescale question posteriors so every rank gets the same total mass (test ranks are uniform)."""
    Q = np.exp(LL - LL.max(1, keepdims=True)); Q /= Q.sum(1, keepdims=True)
    for _ in range(it):
        Q /= Q.sum(0, keepdims=True); Q /= Q.sum(1, keepdims=True)
    return np.log(Q)
T = table(np.ones(len(qs), bool)); W = 0.3
print("val all-data score base", sc(L, np.ones(len(qs), bool)).round(4), "with opp (in-sample table)", sc(apply(T, W), np.ones(len(qs), bool)).round(4),
      "balanced", sc(balance(L), np.ones(len(qs), bool)).round(4), "opp+balanced", sc(balance(apply(T, W)), np.ones(len(qs), bool)).round(4))
idx_all = index(np.ones(len(own), bool))
SAVE = os.environ.get("OPP_SAVE") == "1"  # write data/task2_probs/<BASE>_opp_{val,public,private}.npz (before BAL)
if SAVE: np.savez(f"data/task2_probs/{BASE}_opp_val.npz", logp=apply(T, W))
rows_out = []; changed = 0
for sp in ("public", "private"):
    d = pd.read_parquet(FD / f"opp_{sp}.parquet")
    z = np.load(f"data/task2_probs/{BASE}_{sp}.npz"); Lt = z["logp"]; qids = list(z["qids"])
    pos = {q: i for i, q in enumerate(qids)}; ow = d.player_id.map(pos).to_numpy()
    lv, m = matches(idx_all, d[oc].to_numpy(), d.color.to_numpy())
    A = np.zeros_like(Lt); gm = lv >= 0; np.add.at(A, ow[gm], T[lv[gm], m[gm]])
    p0 = E.decide(np.exp(Lt)); L1 = Lt + W * A
    if SAVE: np.savez(f"data/task2_probs/{BASE}_opp_{sp}.npz", logp=L1, qids=np.array(qids))
    L1 = balance(L1) if BAL else L1; p1 = E.decide(np.exp(L1)); changed += (p0 != p1).sum()
    print(sp, "games matched", gm.mean().round(3), "changed", (p0 != p1).sum())
    print(sp, "pred counts", np.bincount(p1, minlength=10))
    rows_out += list(zip(qids, [E.RANKS[i] for i in p1]))
sub = pd.DataFrame(rows_out, columns=["question_id", "pred_rank"])
from task2.baseline import validate; validate(sub)
sub.to_csv(os.environ.get("OPP_OUT", f"data/submissions/{BASE}_opp.csv"), index=False); print("wrote, total changed", changed)
