#!/bin/bash
# E-118: 競賽一 kgid1 — 從 kgid0 接著練，解凍後 10 個 block（freeze 8），5 epoch，開發版排除 H1（驗證器與測試題共用）
export CC=$HOME/.local/bin/zigcc
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
R=experiments/kgid/runtime/kgid1
L=runs/kgid1.log
$PY kgid.py train --seq ../aicup-go-task1/task1v2_seq.npz --exclude ../aicup-go-task1/excl_H1_rows.npy \
    --h1 H1_folds.npz --out runs/kgid1 --init runs/kgid0/best.pt --freeze 8 --epochs 5 --eval_every 10000 > $L 2>&1 < /dev/null \
  && $PY kgid.py embed --seq ../aicup-go-task1/task1v2_seq.npz --h1 H1_folds.npz --out runs/kgid1 --freeze 8 >> $L 2>&1 < /dev/null \
  && echo ALL_DONE >> $L
if grep -q ALL_DONE $L; then echo "$(date -Iseconds) done: kgid1 emb.npz written" >> $R/orchestrate.log; touch $R/DONE
else echo "$(date -Iseconds) kgid1 exited without ALL_DONE" >> $R/orchestrate.log; touch $R/FAILED; fi
