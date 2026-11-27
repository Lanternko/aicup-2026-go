#!/bin/bash
set -e
cd ~/side_projects/aicup-go-t1eval
PY=~/venvs/aicup-t1/bin/python
LOG=runs/dual3_t1_22.log
> $LOG

$PY - <<'EOF' >> $LOG 2>&1
import numpy as np
from pathlib import Path

def mk(name, p1, p2, w2=0.35):
    z1, z2 = np.load(p1), np.load(p2)
    r1, e1 = z1["rows"], z1["emb"].astype(np.float32)
    r2, e2 = z2["rows"], z2["emb"].astype(np.float32)
    o1, o2 = np.argsort(r1), np.argsort(r2)
    r1, e1 = r1[o1], e1[o1]
    r2, e2 = r2[o2], e2[o2]
    rows = np.intersect1d(r1, r2)
    e1 = e1[np.searchsorted(r1, rows)]
    e2 = e2[np.searchsorted(r2, rows)]
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-9
    e2 /= np.linalg.norm(e2, axis=1, keepdims=True) + 1e-9
    cat = np.concatenate([np.sqrt(1.0 - w2) * e1, np.sqrt(w2) * e2], axis=1).astype(np.float16)
    d = Path(f"runs/seqagg_{name}")
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "emb.npz", rows=rows, emb=cat, epoch=10)
    print(f"wrote {name}: {cat.shape} (w2={w2:.2f})")

mk("dual3_dev_w35",        "runs/seqagg_v2_all4ft/emb.npz",        "runs/seqagg_fp_v2_avg3ft/emb.npz",        0.35)
mk("dual3_full_w35",       "runs/seqagg_v2_all4_fullft/emb.npz",   "runs/seqagg_fp_v2_avg3_fullft/emb.npz",   0.35)
mk("dual3_mega7_full_w35", "runs/seqagg_v2_mega7_fullft/emb.npz",  "runs/seqagg_fp_v2_avg3_fullft/emb.npz",   0.35)
EOF

for n in dual3_dev_w35 dual3_full_w35 dual3_mega7_full_w35; do
  C=runs/candloo_${n}.log
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -m task1.candloo \
      --kgid runs/seqagg_${n}/emb.npz --emb2 --w 0.25 --jos --save runs/joseki/cl_${n}_jos.npz > $C 2>&1
  echo "=== $n ===" >> $LOG
  grep -A1 -E '^== ' $C | grep -vE '^--' >> $LOG
  $PY - $n <<'EOF' >> $LOG
import sys, numpy as np
n = sys.argv[1]
b = np.load(f"runs/joseki/cl_{n}_jos.npz")
for ref_name, ref_path in [("v2_all4ft", "runs/joseki/cl_v2_all4ft_jos.npz"),
                           ("v2_all4_fullft", "runs/joseki/cl_v2_all4_fullft_jos.npz")]:
    a = np.load(ref_path)
    out = [f"{k} {(b[k]-a[k]).mean():+.4f}+-{(b[k]-a[k]).std()/np.sqrt(len(b[k])):.4f}" for k in a.files]
    dp = np.concatenate([b[k] - a[k] for k in ("publ", "priv")])
    print(f"{n} vs {ref_name}: " + " ".join(out) + f" | pub+priv {dp.mean():+.4f}+-{dp.std()/np.sqrt(len(dp)):.4f}")
EOF
done

# Pick the stronger of dual3_full_w35 vs dual3_mega7_full_w35 by pub+priv and generate t1_22
BEST=$($PY - <<'EOF'
import numpy as np
cands = ["dual3_full_w35", "dual3_mega7_full_w35"]
best = max(cands, key=lambda n: np.concatenate([np.load(f"runs/joseki/cl_{n}_jos.npz")[k] for k in ("publ", "priv")]).mean())
print(best)
EOF
)
echo "BEST for t1_22: $BEST" >> $LOG
T=runs/v3bdev/emb.npz,runs/v3bdev_s1/emb.npz,runs/v3bdev_own/emb.npz
F=runs/v3bf/emb.npz,runs/v3bf_s1/emb.npz,runs/v3bf_own/emb.npz
OMP_NUM_THREADS=4 $PY -m task1.verify2 predict2 --out t1_22_dual_p2o2o \
    --emb_train $T --emb $F --emb2 runs/seqagg_${BEST}/emb.npz \
    --kg --rel --n_avg 10 --jos --o2o_tau 0.5 --o2o_min_games 2 > logs/t1_22.log 2>&1
echo "t1_22 rc=$?" >> $LOG
tail -n 8 logs/t1_22.log >> $LOG
echo "ALL DONE" >> $LOG
