#!/bin/bash
# E-160 (gpu5090): Extract KataGo b18 value_head (wr, lead, stdev, own_sharp) at K=8 turns
# (including exact final position t=n) for all 973,579 games in task2_seq.npz -> setkfl/winlead_k8.npz
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/winlead_k8.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

$PY -u winlead_extract.py extract --out runs/winlead_k8 --chunk 50000 --bs 512 >> $L 2>&1 < /dev/null || { say "extract failed"; exit 1; }
$PY -u winlead_extract.py merge --out runs/winlead_k8 --merged setkfl/winlead_k8.npz >> $L 2>&1 < /dev/null || { say "merge failed"; exit 1; }
say "ALL_DONE"
