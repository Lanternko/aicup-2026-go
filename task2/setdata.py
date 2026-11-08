"""Pack per-game features for the question-level set model (``task2.setmodel``).

    python -m task2.setdata   # -> data/set/set_pol.npz (copy to the GPU box)
    python -m task2.setdata --opp   # + the opponent-move policies' features -> data/set/set_pol2.npz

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opp", action="store_true", help="append the opponent-move policies' 160 features")
    a = ap.parse_args()
    out = OUT.with_name("set_pol2.npz") if a.opp else OUT
    pols = [FEATS] + ([FEATS_OPP] if a.opp else [])
    seq = dict(np.load(SEQ))
    g = E.load_train()
    pid = g.meta.player_id.to_numpy()
    assert len(pid) == (seq["group"] <= 1).sum(), "seq rows must follow evalkit.load_train order"
    f0, f1 = (np.load(f) for f in FOLDS)
    tr = np.concatenate([f0, f1])
    Xtr = np.hstack([base(seq, tr)] + [np.vstack([lookup(F[1], f0), lookup(F[0], f1)]) for F in pols])
    key = np.char.add(pid[tr].astype(str), np.where(seq["black"][tr] == 1, "|B", "|W"))
    _, tr_key = np.unique(key, return_inverse=True)

    def both(rows):
        b = base(seq, rows)
        return [np.hstack([b] + [lookup(F[k], rows) for F in pols]).astype(np.float16) for k in (0, 1)]

    uval = np.unique(seq["val_rows"])
    pos = {r: i for i, r in enumerate(uval)}
    v0, v1 = both(uval)
    te = np.flatnonzero(seq["group"] >= 2)
    t0, t1 = both(te)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, n_pol=len(pols), tr_X=Xtr.astype(np.float16), tr_y=seq["label"][tr].astype(np.int8), tr_key=tr_key.astype(np.int32),
             tr_rows=tr, val_X_f0=v0, val_X_f1=v1,
             val_idx=np.array([pos[r] for r in seq["val_rows"]]), val_owner=seq["val_owner"],
             val_truth=seq["val_truth"], val_sizes=seq["val_sizes"],
             te_X_f0=t0, te_X_f1=t1, te_rows=te, te_owner=seq["test_owner"][te], te_group=seq["group"][te])
    print(f"wrote {out}: train {Xtr.shape}, {tr_key.max() + 1} (player, colour) keys; "
          f"val games {len(uval)}, test games {len(te)}")


if __name__ == "__main__":
    main()
