#!/usr/bin/env bash
set -euo pipefail
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python

echo "=== [$(date +%H:%M:%S)] E-177a Embed own-side for all 5 foxpol models ==="
for run in seqoid_fp_v2 seqoid_fp_v2b seqoid_fp_s0_m03 seqoid_fp_s1_m03 seqoid_fp_s2_m03; do
  if [ ! -f "runs/$run/pred_trall_own_7.npz" ]; then
    echo "--- embedding own for $run ---"
    $PY -u seqoid.py embed --data task2_seq.npz --players task2_player.npy \
      --dump_own runs/t2dump_foxpol_own \
      --sets valall_own,trall_own_0,trall_own_1,trall_own_2,trall_own_3,trall_own_4,trall_own_5,trall_own_6,trall_own_7 \
      --out "runs/$run"
  fi
done

echo "=== [$(date +%H:%M:%S)] E-177b Train 4th Orthogonal Coordinate Backbone t2_embed2 (6L d=384, 256 moves, 7903 classes!) ==="
$PY -u t2_embed2.py --data task2_seq.npz --players task2_player.npy \
  --epochs 12 --bs 384 --seq_len 256 --d 384 --layers 6 --margin 0.30 --seed 42 \
  --out runs/t2_embed2_m03

echo "=== [$(date +%H:%M:%S)] E-177 ALL_DONE ==="
