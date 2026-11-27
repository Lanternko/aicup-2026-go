#!/bin/bash
# E-018 kfl-B 集合評估（5090-3）：set_pfkfla.npz 的 kfl own/opp 區塊換成 kfl-B（task2/kflbset.py，CPU）→ 10 seed，
#   設定同 run_set.sh。輸出在就跳過（log 有 done 的 seed 不重跑），可整支重送。
export NUMBA_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2/setkfl
PY=~/venvs/gtzan/bin/python
LOG=../runs/kflBset.log
[ -f set_pfkflBa.npz ] || $PY ../kflbset.py set_pfkfla.npz ../runs/kfl0 ../runs/kfl1 ../runs/kflB0 ../runs/kflB1 \
  ../task2_seq.npz set_pfkflBa.npz >> $LOG 2>&1 || exit 1
mkdir -p runs
for s in 0 1 2 3 4 5 6 7 8 9; do
  o=runs/set_pfkflBa_s$s
  grep -q "^done;" $o.log 2>/dev/null && continue
  $PY setmodel.py --data set_pfkflBa.npz --out $o --seed $s --epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 \
    --lr 3e-4 --stream split --emb set_emb.npz > $o.log 2>&1 || exit 1
done
echo ALL_DONE >> $LOG
