#!/bin/bash
# E-114: 競賽一 B1 — KataGo humanv0 主幹微調做玩家辨識（kgid0，開發版排除 H1，6 epoch）
export CC=$HOME/.local/bin/zigcc
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
R=experiments/kgid/runtime/kgid0
L=runs/kgid0.log
$PY kgid.py train --seq ../aicup-go-task1/task1v2_seq.npz --exclude ../aicup-go-task1/excl_H1_rows.npy \
    --h1 H1_folds.npz --out runs/kgid0 --epochs 6 > $L 2>&1 < /dev/null \
  && $PY kgid.py embed --seq ../aicup-go-task1/task1v2_seq.npz --h1 H1_folds.npz --out runs/kgid0 >> $L 2>&1 < /dev/null \
  && echo ALL_DONE >> $L
if grep -q ALL_DONE $L; then echo "$(date -Iseconds) done: kgid0 emb.npz written" >> $R/orchestrate.log; touch $R/DONE
else echo "$(date -Iseconds) kgid0 exited without ALL_DONE" >> $R/orchestrate.log; touch $R/FAILED; fi
