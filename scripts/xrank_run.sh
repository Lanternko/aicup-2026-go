#!/bin/bash
# E-140: pairwise cross-encoder re-ranker (task1/xrank.py). gq job on 5090-3; resumable (same command continues).
#   xrank_run.sh <run name> [extra train args]      e.g. xrank_run.sh xrank1 --comp_frac 0.5
cd ~/side_projects/aicup-go-task2 || exit 1
export CC=$HOME/.local/bin/zigcc
PY=~/venvs/gtzan/bin/python
R=${1:-xrank0}; shift
COMMON="--seq ../aicup-go-task1/task1v2_seq_fox.npz --h1 H1_folds.npz --dump runs/kgid1fox13k --enc runs/seqagg_fox6k5/best.pt --enc_fox 6500"
mkdir -p logs runs/$R
$PY xrank.py train $COMMON --out runs/$R --steps 12000 --eval_every 2000 "$@" >> logs/$R.log 2>&1
rc=$?
[ $rc -ne 0 ] && exit $rc
[ -f runs/$R/log.json ] || exit 0   # yielded on SIGTERM: gq reruns this script
$PY xrank.py score $COMMON --out runs/$R --diag ../aicup-go-t1eval/runs/diag "$@" >> logs/${R}_score.log 2>&1
