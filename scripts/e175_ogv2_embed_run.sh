#!/usr/bin/env bash
set -euo pipefail
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python

echo "=== [$(date +%H:%M:%S)] Build Z-Normed komi-fixed 6-model Trunk2+3 (fp5 + og1) ==="
RUNS="runs/seqoid_fp_v2,runs/seqoid_fp_v2b,runs/seqoid_fp_s0_m03,runs/seqoid_fp_s1_m03,runs/seqoid_fp_s2_m03,runs/seqoid_og_f"
WTS="0.12,0.12,0.14,0.14,0.14,0.34"
for kk in 100:1.0 75:0.75 50:0.5; do
  k=${kk%%:*}; kv=${kk##*:}
  $PY -u oppfeat_ens_v2.py --runs "$RUNS" --weights "$WTS" --znorm --keep "$kv" \
    --csls_alpha 0.30 --rematch_th 0.48 --winlead setkfl/winlead_k8.npz \
    --out "setkfl/soid_fp5og1_z_k${k}.tmp.npz"
  mv "setkfl/soid_fp5og1_z_k${k}.tmp.npz" "setkfl/soid_fp5og1_z_k${k}.npz"
done

echo "=== [$(date +%H:%M:%S)] E-175b JointSeqRankV2 on foxpol trunk (K=96, 5-fold OOF) ==="
$PY -u seqrank_v2.py \
  --data task2_seq.npz --players task2_player.npy \
  --dump_own runs/t2dump_foxpol_own --dump_opp runs/t2dump_foxpol_opp \
  --winlead setkfl/winlead_k8.npz --set setkfl/set_pfkfla.npz \
  --epochs 6 --bs 256 --K 96 --folds 5 \
  --out runs/seqrank_v2_foxpol_k96

echo "=== [$(date +%H:%M:%S)] E-175 ALL_DONE ==="
