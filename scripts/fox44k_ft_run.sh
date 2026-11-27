#!/bin/bash
set -e
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
T1=../aicup-go-task1
B="--seq $T1/task1v2_seq.npz --exclude $T1/excl_H1_rows.npy --h1 H1_folds.npz --dump runs/kgid1 --epochs 4 --save_last --no_tok --init runs/seqagg_fox44k/best.pt"
$PY seqagg.py train $B --lr 3e-5 --w_lr 3e-4 --out runs/seqagg_fox44k_ft3e5 > runs/seqagg_fox44k_ft.log 2>&1
$PY seqagg.py train $B --lr 1e-4 --w_lr 5e-4 --out runs/seqagg_fox44k_ft1e4 >> runs/seqagg_fox44k_ft.log 2>&1
