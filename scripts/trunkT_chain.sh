#!/bin/bash
# 競賽二主幹探針（Fable 第二次諮詢追問 4 第 2 項）：凍結 humanv0 trunk（每盤 48 個本方局面 × 3 階段）→ PCA256，
#   併到 set_emb.npz 成 set_embT.npz → ens30 三配方（pfkfxa、pfkfla、pfkfxza）各 10 seed，設定同 run_set.sh。
# 可接續（gq spec 6.5）：dump 每 2,000 盤一個 part、重跑跳過；PCA／emb 檔在就跳過；set run 的 log 有 done 就跳過。
# 對照：同目錄 runs/set_<配方>_s0..9（ens30）。
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
LOG=runs/trunk_t2.log
[ -f runs/trunk_t2_pca.npz ] || $PY trunkfeat.py dump --out runs/trunk_t2 >> $LOG 2>&1 || exit 1
[ -f setkfl/set_embT.npz ] || $PY trunkfeat.py emb >> $LOG 2>&1 || exit 1
cd setkfl
for n in pfkfxa pfkfla pfkfxza; do
  for s in 0 1 2 3 4 5 6 7 8 9; do
    o=runs/set_${n}T_s$s
    grep -q "^done;" $o.log 2>/dev/null && continue
    $PY setmodel.py --data set_$n.npz --out $o --seed $s --epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 \
      --lr 3e-4 --stream split --emb set_embT.npz > $o.log 2>&1 || exit 1
  done
  echo "SET_DONE $n" >> ../$LOG
done
echo ALL_DONE >> ../$LOG
