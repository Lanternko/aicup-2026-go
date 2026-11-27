#!/usr/bin/env bash
set -euo pipefail
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python

echo "=== [$(date +%H:%M:%S)] E-176 Embed own-side for all 6 fine-tuned kgid1 models (for Same-Color Dual Prototypes + Top-50 Game-Max!) ==="
for run in seqoid_v2b_m03 seqoid_v2s1_m03 seqoid_v2s2_m03 seqoid_v2s3_m03 seqoid_v2_f seqoid_v2b_f; do
  if [ ! -f "runs/$run/pred_trall_own_7.npz" ]; then
    echo "--- embedding own for $run ---"
    $PY -u seqoid.py embed --data task2_seq.npz --players task2_player.npy \
      --dump_own runs/t2dump_own \
      --sets valall_own,trall_own_0,trall_own_1,trall_own_2,trall_own_3,trall_own_4,trall_own_5,trall_own_6,trall_own_7 \
      --out "runs/$run"
  fi
done
echo "=== [$(date +%H:%M:%S)] E-176 ALL_DONE ==="
