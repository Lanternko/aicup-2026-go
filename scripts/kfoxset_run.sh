#!/bin/bash
# E-124 野狐集合評估（5090-3）：set_pfkfla.npz 的 kfl own/opp 區塊換成 kfox（task2/kflbset.py，CPU；kfox0 排除
#   fold1、kfox1 排除 fold0，和 kfl0/kfl1 同折，訓練列由沒看過它的模型給值）→ 10 seed，設定同 run_set.sh／ens30。
#   主要比較：ens30 的 pfkfla 換成 pfkfoxa；次要：ens30＋pfkfoxa 並列（不用另外訓練）。
#   輸出在就跳過（log 有 done 的 seed 不重跑），可整支重送。
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2/setkfl
PY=~/venvs/gtzan/bin/python
LOG=../runs/kfoxset.log
[ -f set_pfkfoxa.npz ] || $PY ../kflbset.py set_pfkfla.npz ../runs/kfl0 ../runs/kfl1 ../runs/kfox0 ../runs/kfox1 \
  ../task2_seq.npz set_pfkfoxa.npz >> $LOG 2>&1 || { echo BUILD_FAIL >> $LOG; exit 1; }
mkdir -p runs
for s in 0 1 2 3 4 5 6 7 8 9; do
  o=runs/set_pfkfoxa_s$s
  grep -q "^done;" $o.log 2>/dev/null && continue
  $PY setmodel.py --data set_pfkfoxa.npz --out $o --seed $s --epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 \
    --lr 3e-4 --stream split --emb set_emb.npz > $o.log 2>&1 < /dev/null || { echo "FAIL s$s" >> $LOG; exit 1; }
done
echo ALL_DONE >> $LOG
