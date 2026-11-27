#!/bin/bash
set -e
cd ~/side_projects/aicup-go-t1eval
PY=~/venvs/aicup-t1/bin/python
LOG=runs/dual_test.log
> $LOG

# Build 512-dim concatenated embeddings (two unaligned backbones: kgid1 v2_all4ft + kgid_foxpol3 fp_v2_s0ft)
$PY - <<'EOF' >> $LOG 2>&1
import os, numpy as np
from pathlib import Path

z1 = np.load("runs/seqagg_v2_all4ft/emb.npz")
z2 = np.load("runs/seqagg_fp_v2_s0ft/emb.npz")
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

for w2 in (0.25, 0.35, 0.50):
    w1 = 1.0 - w2
    cat = np.concatenate([np.sqrt(w1) * e1, np.sqrt(w2) * e2], axis=1).astype(np.float16)
    name = f"dual_w{int(w2*100)}"
    d = Path(f"runs/seqagg_{name}")
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "emb.npz", rows=rows, emb=cat, epoch=10)
    print(f"wrote {name}: {cat.shape} (w1={w1:.2f}, w2={w2:.2f})")
EOF

for n in fp_v2_s0ft dual_w25 dual_w35 dual_w50; do
  C=runs/candloo_dual_${n}.log
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -m task1.candloo \
      --kgid runs/seqagg_${n}/emb.npz --emb2 --w 0.25 --jos --save runs/joseki/cl_${n}_jos.npz > $C 2>&1
  echo "=== $n ===" >> $LOG
  grep -A1 -E '^== ' $C | grep -vE '^--' >> $LOG
  $PY - $n <<'EOF' >> $LOG
import sys, numpy as np
n = sys.argv[1]
b = np.load(f"runs/joseki/cl_{n}_jos.npz")
a = np.load("runs/joseki/cl_v2_all4ft_jos.npz")
out = []
for k in a.files:
    d = b[k] - a[k]
    out.append(f"{k} {d.mean():+.4f}+-{d.std()/np.sqrt(len(d)):.4f}")
d3 = np.concatenate([b[k] - a[k] for k in a.files if k != "H1"])
dp = np.concatenate([b[k] - a[k] for k in ("publ", "priv")])
print(f"{n} vs v2_all4ft+jos: " + " ".join(out) + f" | 3-pool {d3.mean():+.4f}+-{d3.std()/np.sqrt(len(d3)):.4f} | pub+priv {dp.mean():+.4f}+-{dp.std()/np.sqrt(len(dp)):.4f}")
EOF
done
echo "DONE" >> $LOG
