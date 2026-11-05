"""Pick the games to analyse with KataGo (runs on the GPU box): ``python kgrows.py task2_seq.npz``.

Writes rows_{test,val,train}.npy: all test games; the games of the first ``N_VALQ`` validation
questions of each rank (sizes balanced, same questions as evalkit); ``N_TRAIN`` training games per
rank, chosen at random (about 1000+ players per rank, so few games per player).
"""
import sys

import numpy as np

N_VALQ, N_TRAIN = 80, 1200

d = np.load(sys.argv[1])
g, lab = d["group"], d["label"]
np.save("rows_test.npy", np.flatnonzero(g >= 2))
owner, truth = d["val_owner"], d["val_truth"]
keep_q = np.concatenate([np.flatnonzero(truth == r)[:N_VALQ] for r in range(10)])
np.save("rows_valq.npy", np.sort(keep_q))
np.save("rows_val.npy", d["val_rows"][np.isin(owner, keep_q)])
rng = np.random.default_rng(0)
out = []
tr = np.flatnonzero(g == 0)
for r in range(10):
    rows = tr[lab[tr] == r]
    rng.shuffle(rows)
    out.append(rows[:N_TRAIN])
np.save("rows_train.npy", np.sort(np.concatenate(out)))
print({k: len(np.load(f"rows_{k}.npy")) for k in ("test", "val", "train", "valq")})
