"""Pack per-game features for the question-level set model (``task2.setmodel``).

    python -m task2.setdata   # -> data/set/set_pol.npz (copy to the GPU box)
    python -m task2.setdata --opp   # + the opponent-move policies' features -> data/set/set_pol2.npz
    python -m task2.setdata --extra data/set/movefeat.npz --name set_mv   # + per-game feature blocks

Per game: [n_moves, black, hd] + the 160 rank-policy features (``polfeat``). Training games use
the out-of-fold features (fold 0 scored by the fold-1 policy and vice versa, as in ``polhgb``);
validation and test games get both policies' features (``*_f0`` / ``*_f1``), the model is run on
each and the log-probs averaged. ``tr_key`` groups training games by (player, colour) -- a test
question is one player in one colour -- so the trainer can sample questions of 5-20 games.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import evalkit as E
from .polhgb import FEATS, FOLDS, SEQ, base, lookup

OUT = Path("data/set/set_pol.npz")
# opponent-move policies (rankpolicy --side opp), same folds: po0 trained on fold 0, scored fold 1
FEATS_OPP = ("data/runs/po0/feat.npz", "data/runs/po1/feat.npz")


def lookup_z(z, rows):
    pos = {r: i for i, r in enumerate(z["rows"])}
    return z["feat"][[pos[r] for r in rows]].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opp", action="store_true", help="append the opponent-move policies' 160 features")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="npz files (rows, feat, side: 0 shared / 1 target / 2 opponent) appended after the policies")
    ap.add_argument("--name", default="", help="output file stem (default set_pol / set_pol2)")
    ap.add_argument("--pols", nargs="*", default=[],
                    help="rank-policy feature pairs 'fold0_model_feat,fold1_model_feat' replacing the default pf0/pf1")
    ap.add_argument("--common", action="store_true",
                    help="keep only training games every policy scored (kfc: 50%% of players); writes tr_sel")
    a = ap.parse_args()
    out = OUT.with_name(f"{a.name}.npz") if a.name else OUT.with_name("set_pol2.npz") if a.opp else OUT
    pols = ([tuple(x.split(",")) for x in a.pols] or [FEATS]) + ([FEATS_OPP] if a.opp else [])
    seq = dict(np.load(SEQ))
    g = E.load_train()
    pid = g.meta.player_id.to_numpy()
    assert len(pid) == (seq["group"] <= 1).sum(), "seq rows must follow evalkit.load_train order"
    f0, f1 = (np.load(f) for f in FOLDS)
    tr = np.concatenate([f0, f1])
    tr_sel = np.arange(len(tr))
    if a.common:  # policy k scores the other fold: F[1] holds fold-0 rows, F[0] fold-1 rows
        def has(rows, path):
            return np.isin(rows, np.load(path)["rows"])
        k0 = np.logical_and.reduce([has(f0, F[1]) for F in pols])
        k1 = np.logical_and.reduce([has(f1, F[0]) for F in pols])
        tr_sel = np.flatnonzero(np.concatenate([k0, k1]))
        f0, f1 = f0[k0], f1[k1]
        tr = np.concatenate([f0, f1])
        print(f"--common: kept {len(f0)} fold-0 and {len(f1)} fold-1 training games", flush=True)
    extras = [np.load(f) for f in a.extra]
    Xtr = np.hstack([base(seq, tr)] + [np.vstack([lookup(F[1], f0), lookup(F[0], f1)]) for F in pols]
                    + [lookup_z(e, tr) for e in extras])
    # stream columns (raw): base shared; policy k: own 3+160k.., opp 83+160k..; extras by their side
    own_cols, opp_cols = [0, 1, 2], [0, 1, 2]
    for k in range(len(pols)):
        own_cols += list(range(3 + 160 * k, 83 + 160 * k))
        opp_cols += list(range(83 + 160 * k, 163 + 160 * k))
    c = 3 + 160 * len(pols)
    for e in extras:
        for sd in e["side"]:
            if sd in (0, 1):
                own_cols.append(c)
            if sd in (0, 2):
                opp_cols.append(c)
            c += 1
    key = np.char.add(pid[tr].astype(str), np.where(seq["black"][tr] == 1, "|B", "|W"))
    _, tr_key = np.unique(key, return_inverse=True)

    def both(rows):
        b = base(seq, rows)
        return [np.hstack([b] + [lookup(F[k], rows) for F in pols] + [lookup_z(e, rows) for e in extras])
                .astype(np.float16) for k in (0, 1)]

    uval = np.unique(seq["val_rows"])
    pos = {r: i for i, r in enumerate(uval)}
    v0, v1 = both(uval)
    te = np.flatnonzero(seq["group"] >= 2)
    t0, t1 = both(te)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, n_pol=len(pols), own_cols=np.array(own_cols), opp_cols=np.array(opp_cols), tr_X=Xtr.astype(np.float16), tr_y=seq["label"][tr].astype(np.int8), tr_key=tr_key.astype(np.int32),
             tr_rows=tr, tr_sel=tr_sel, val_X_f0=v0, val_X_f1=v1,
             val_idx=np.array([pos[r] for r in seq["val_rows"]]), val_owner=seq["val_owner"],
             val_truth=seq["val_truth"], val_sizes=seq["val_sizes"],
             te_X_f0=t0, te_X_f1=t1, te_rows=te, te_owner=seq["test_owner"][te], te_group=seq["group"][te])
    print(f"wrote {out}: train {Xtr.shape}, {tr_key.max() + 1} (player, colour) keys; "
          f"val games {len(uval)}, test games {len(te)}")


if __name__ == "__main__":
    main()
