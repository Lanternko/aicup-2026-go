#!/bin/bash
# E-160 part 2 (gpu5090-3): Extract KataGo b18 value_head chunks 12..20 in parallel with gpu5090 (0..12)
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/winlead_k8_p2.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

$PY -u winlead_extract.py extract --out runs/winlead_k8 --chunk 50000 --start_chunk 12 --end_chunk 20 --bs 128 >> $L 2>&1 < /dev/null || { say "extract p2 failed"; exit 1; }
say "ALL_DONE_P2"
