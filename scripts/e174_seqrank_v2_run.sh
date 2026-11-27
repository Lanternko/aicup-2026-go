#!/usr/bin/env bash
set -euo pipefail
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python

echo "=== [$(date +%H:%M:%S)] E-174 JointSeqRankV2 (K=96, komi-fixed winlead, 5-fold OOF) START ==="
$PY -u seqrank_v2.py \
  --data task2_seq.npz --players task2_player.npy \
  --dump_own runs/t2dump_own --dump_opp runs/t2dump_opp \
  --winlead setkfl/winlead_k8.npz --set setkfl/set_pfkfla.npz \
  --epochs 6 --bs 256 --K 96 --folds 5 \
  --out runs/seqrank_v2_k96

echo "=== [$(date +%H:%M:%S)] E-174b JointSeqRankV2 on fm03 trunk (K=96, 5-fold OOF) START ==="
$PY -u seqrank_v2.py \
  --data task2_seq.npz --players task2_player.npy \
  --dump_own runs/t2dump_fm03_own --dump_opp runs/t2dump_fm03_opp \
  --winlead setkfl/winlead_k8.npz --set setkfl/set_pfkfla.npz \
  --epochs 6 --bs 256 --K 96 --folds 5 \
  --out runs/seqrank_v2_fm03_k96

echo "=== [$(date +%H:%M:%S)] E-174 ALL_DONE ==="
