#!/bin/bash
# E-115: 競賽一 B1 最終版 — kgid 不排除 H1，加 group 1 與測試題候選人（kgidf，5 epoch，存最後一版）
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
R=experiments/kgid/runtime/kgidf
L=runs/kgidf.log
$PY kgid.py train --seq ../aicup-go-task1/task1v2_seq.npz --h1 H1_folds.npz --out runs/kgidf --epochs 5 \
    --use_eval --use_cand --save_last --eval_every 30000 > $L 2>&1 < /dev/null \
  && $PY kgid.py embed --seq ../aicup-go-task1/task1v2_seq.npz --h1 H1_folds.npz --out runs/kgidf >> $L 2>&1 < /dev/null \
  && echo ALL_DONE >> $L
if grep -q ALL_DONE $L; then echo "$(date -Iseconds) done: kgidf emb.npz written" >> $R/orchestrate.log; touch $R/DONE
else echo "$(date -Iseconds) kgidf exited without ALL_DONE" >> $R/orchestrate.log; touch $R/FAILED; fi
