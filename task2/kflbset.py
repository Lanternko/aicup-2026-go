"""Set-model data for E-018 kfl-B, built on the GPU box from set_pfkfla.npz (no evalkit needed).

    cd setkfl && python ../kflbset.py set_pfkfla.npz ../runs/kfl0 ../runs/kfl1 ../runs/kflB0 ../runs/kflB1 \
        ../task2_seq.npz set_pfkflBa.npz

Base layout (setdata --pols pf kfl_own kfl_opp kfa_own kfa_opp): 3 base columns, then 160 per feature file, so
kfl_own is columns 163:323 and kfl_opp 323:483. Checked first: those blocks equal the kfl0/kfl1 features
(training rows: fold-0 games from kfl1, fold-1 games from kfl0; val/test: f0 from kfl0, f1 from kfl1).

kfl-B uses player folds orthogonal to the old ones: kflB0 trained on foldB0 and scored foldB1 + val + test,
kflB1 the reverse. Every training game therefore gets exactly one out-of-fold kfl-B value (from the model that
did not see it), whichever old fold it is in; val/test f0 <- kflB0, f1 <- kflB1. Rows and order are the base
file's, so set_emb.npz and every other column stay valid.
"""
import sys

import numpy as np

base, k0, k1, b0, b1, seqf, out = sys.argv[1:8]
b = dict(np.load(base))
assert int(b["n_pol"]) == 5 and b["tr_X"].shape[1] == 803, (b["n_pol"], b["tr_X"].shape)
tr_rows, te_rows = b["tr_rows"], b["te_rows"]
val_rows = np.unique(np.load(seqf)["val_rows"])
assert len(val_rows) == len(b["val_X_f0"]) and len(te_rows) == len(b["te_X_f0"])
BLK = {"own": slice(163, 323), "opp": slice(323, 483)}


def load(d, side):
    z = np.load(f"{d}/feat_{side}.npz")
    return z["rows"], z["feat"]


def take(rows_f, F, rows):
    i = np.searchsorted(rows_f, rows)
    i = np.minimum(i, len(rows_f) - 1)
    ok = rows_f[i] == rows
    return i, ok


for side, sl in BLK.items():
    # 1. the base block really is kfl (sample check)
    r0, F0 = load(k0, side)
    r1, F1 = load(k1, side)
    assert (np.diff(r0) > 0).all() and (np.diff(r1) > 0).all()
    i, ok = take(r0, F0, val_rows)
    assert ok.all()
    assert np.allclose(b["val_X_f0"][:, sl].astype(np.float32), F0[i].astype(np.float16).astype(np.float32),
                       equal_nan=True), f"{side}: val f0 block is not kfl0"
    s = np.random.default_rng(0).choice(len(tr_rows), 20000, replace=False)
    i0, ok0 = take(r0, F0, tr_rows[s])
    i1, ok1 = take(r1, F1, tr_rows[s])
    ref = np.where(ok0[:, None], F0[i0], F1[i1]).astype(np.float16).astype(np.float32)
    assert (ok0 ^ ok1).all(), "each training game should be scored by exactly one kfl model"
    assert np.allclose(b["tr_X"][s, sl].astype(np.float32), ref, equal_nan=True), f"{side}: train block is not kfl"
    del F0, F1

    # 2. replace with kfl-B
    rb0, G0 = load(b0, side)
    rb1, G1 = load(b1, side)
    assert (np.diff(rb0) > 0).all() and (np.diff(rb1) > 0).all()
    i0, ok0 = take(rb0, G0, tr_rows)
    i1, ok1 = take(rb1, G1, tr_rows)
    assert (ok0 ^ ok1).all(), f"{side}: {(ok0 & ok1).sum()} training games in both kfl-B files, {(~ok0 & ~ok1).sum()} in none"
    b["tr_X"][:, sl] = np.where(ok0[:, None], G0[i0], G1[i1]).astype(np.float16)
    for key, rows in (("val", val_rows), ("te", te_rows)):
        for f, (rr, G) in enumerate(((rb0, G0), (rb1, G1))):
            i, ok = take(rr, G, rows)
            assert ok.all(), f"{side}: {key} rows missing from kflB{f}"
            b[f"{key}_X_f{f}"][:, sl] = G[i].astype(np.float16)
    print(f"{side}: replaced; training games from kflB0 {ok0.sum()}, kflB1 {ok1.sum()}", flush=True)
    del G0, G1

np.savez(out + ".tmp.npz", **b)
import os
os.replace(out + ".tmp.npz", out)
print("wrote", out, flush=True)
