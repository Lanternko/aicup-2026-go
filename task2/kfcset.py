"""Set-model data for E-017 kfc, built on the GPU box from an existing setdata file (no evalkit needed).

    python kfcset.py set_pfkfxa.npz ../runs/kfc0 ../runs/kfc1 <out_dir>

kfc was scored on 50% of the training players (``kgft.py score --score_subset``), so every variant keeps
only those training games (``tr_sel``: positions in the base file's training order, which setmodel
uses to select the matching ``set_emb.npz`` rows). Base layout (setdata --pols): 3 base columns, then
160 per feature file: pf, kfx_own, kfx_opp, kfa_own, kfa_opp. Writes
    set_pfkfxa_h.npz          the baseline on the same games
    set_pfkfca_h{s96,full}.npz   kfx_own + kfx_opp -> one kfc file (val/test from the stratified-96 or full-game scoring)
    set_pfkfxca_h{s96,full}.npz  kfc appended after kfa
Training games always use the stratified-96 features (fold 0 games scored by kfc1, fold 1 by kfc0).
--cond scoring writes the same values to moves_own and moves_opp (each position gets the heads of its own
side), so feat_own == feat_opp and kfc is a single 160-column file: target's moves under the own heads, the
opponent's moves under the opponent heads. kfx's two cross blocks (own heads on the opponent's moves and the
reverse) have no kfc counterpart. Feature files: feat_own_<tag>.npz or the float16 copy h_own_<tag>.npz.
"""
import sys
from pathlib import Path

import numpy as np

base, d0, d1, out = sys.argv[1:5]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
b = dict(np.load(base))
assert int(b["n_pol"]) == 5 and b["tr_X"].shape[1] == 803


def load(d, tag):
    f = Path(f"{d}/feat_own_{tag}.npz")
    z = np.load(f if f.exists() else f"{d}/h_own_{tag}.npz")
    return {r: i for i, r in enumerate(z["rows"])}, z["feat"]


tr_rows = b["tr_rows"]
c0 = load(d0, "s96")  # kfc0: trained on fold 0, scored fold-1 games
c1 = load(d1, "s96")
keep = np.array([(r in c0[0]) or (r in c1[0]) for r in tr_rows])
tr_sel = np.flatnonzero(keep)
rows_k = tr_rows[tr_sel]
print(f"kept {len(tr_sel)}/{len(tr_rows)} training games", flush=True)


tr_kfc = np.empty((len(rows_k), 160), np.float32)
for j, r in enumerate(rows_k):
    pos, F = c0 if r in c0[0] else c1
    tr_kfc[j] = F[pos[r]]
# val/test game ids: the kfc feature files hold val+test rows besides the training ones; the base file stores
# val games as unique(seq val_rows) and test games as te_rows, in ascending row order for both
te_rows = b["te_rows"]
ev0 = np.array(sorted(set(c0[0]) - set(tr_rows)))  # val + test rows, ascending
val_rows = np.setdiff1d(ev0, te_rows)
assert len(val_rows) == b["val_X_f0"].shape[0] and len(te_rows) == b["te_X_f0"].shape[0]


def ev_block(d, tag, rows):
    pos, F = load(d, tag)
    return np.stack([F[pos[r]] for r in rows]).astype(np.float32)


key = b["tr_key"][tr_sel]
_, key = np.unique(key, return_inverse=True)
common = dict(tr_y=b["tr_y"][tr_sel], tr_key=key.astype(np.int32), tr_rows=rows_k, tr_sel=tr_sel,
              **{k: b[k] for k in ("val_idx", "val_owner", "val_truth", "val_sizes", "te_rows", "te_owner", "te_group")})


def cols(n_pol):
    own, opp = [0, 1, 2], [0, 1, 2]
    for k in range(n_pol):
        own += list(range(3 + 160 * k, 83 + 160 * k))
        opp += list(range(83 + 160 * k, 163 + 160 * k))
    return np.array(own), np.array(opp)


def write(name, n_pol, tr_X, ev):
    o, p = cols(n_pol)
    np.savez(out / f"set_{name}.npz", n_pol=n_pol, own_cols=o, opp_cols=p, tr_X=tr_X.astype(np.float16), **ev, **common)
    print("wrote", name, tr_X.shape, flush=True)


trb = b["tr_X"][tr_sel]
write("pfkfxa_h", 5, trb, {k: b[k] for k in ("val_X_f0", "val_X_f1", "te_X_f0", "te_X_f1")})
for tag in ("s96", "full"):
    ev = {}
    for f, d in ((0, d0), (1, d1)):
        for s, rows in (("val", val_rows), ("te", te_rows)):
            ev[(s, f)] = ev_block(d, tag, rows)
    rep = {f"{s}_X_f{f}": np.hstack([b[f"{s}_X_f{f}"][:, :163], ev[(s, f)], b[f"{s}_X_f{f}"][:, 483:]]).astype(np.float16)
           for s in ("val", "te") for f in (0, 1)}
    write(f"pfkfca_h{tag}", 4, np.hstack([trb[:, :163], tr_kfc, trb[:, 483:]]), rep)
    side = {f"{s}_X_f{f}": np.hstack([b[f"{s}_X_f{f}"], ev[(s, f)]]).astype(np.float16)
            for s in ("val", "te") for f in (0, 1)}
    write(f"pfkfxca_h{tag}", 6, np.hstack([trb, tr_kfc]), side)
