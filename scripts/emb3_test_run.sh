#!/bin/bash
set -e
cd ~/side_projects/aicup-go-t1eval
PY=~/venvs/aicup-t1/bin/python
LOG=runs/emb3_test.log
> $LOG

run_e3() {
  tag=$1; e2=$2; e3=$3
  C=runs/candloo_e3_${tag}.log
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -m task1.candloo \
      --kgid runs/seqagg_${e2}/emb.npz --emb2 --emb3 runs/seqagg_${e3}/emb.npz \
      --w 0.25 --jos --save runs/joseki/cl_e3_${tag}_jos.npz > $C 2>&1
  echo "=== e3_${tag} (emb2=${e2}, emb3=${e3}) ===" >> $LOG
  grep -A1 -E '^== ' $C | grep -vE '^--' >> $LOG
  $PY - $tag <<'EOF' >> $LOG
import sys, numpy as np
t = sys.argv[1]
b = np.load(f"runs/joseki/cl_e3_{t}_jos.npz")
for ref_name, ref_path in [("v2_all4ft", "runs/joseki/cl_v2_all4ft_jos.npz"),
                           ("v2_all4_fullft", "runs/joseki/cl_v2_all4_fullft_jos.npz"),
                           ("dual3_full_w35", "runs/joseki/cl_dual3_full_w35_jos.npz")]:
    a = np.load(ref_path)
    out = [f"{k} {(b[k]-a[k]).mean():+.4f}+-{(b[k]-a[k]).std()/np.sqrt(len(b[k])):.4f}" for k in a.files]
    dp = np.concatenate([b[k] - a[k] for k in ("publ", "priv")])
    print(f"e3_{t} vs {ref_name}: " + " ".join(out) + f" | pub+priv {dp.mean():+.4f}+-{dp.std()/np.sqrt(len(dp)):.4f}")
EOF
}

run_e3 dev  v2_all4ft      fp_v2_avg3ft
run_e3 full v2_all4_fullft fp_v2_avg3_fullft
echo "ALL DONE" >> $LOG
