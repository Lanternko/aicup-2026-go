#!/bin/bash
# E-145 第二輪：集合模型對「訓練對手比例 f」的穩健性。特徵檔沿用 setkfl/oid_k{100,75,50}.npz。
#   mix：每盤訓練盤隨機取三份特徵之一（混合保留比例）；k100x／k75x：單一比例訓練。每個成員另外輸出三種驗證特徵下的 val_logp_<檔名>，
#   可以排出「訓練比例 × 測試比例」的交叉表。3 配方 × 10 seed，輸出 setkfl/runs/oid/<組>/；log runs/oidmix.log，結尾 ALL_DONE。
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=4
cd ~/side_projects/aicup-go-task2/setkfl
PY=~/venvs/gtzan/bin/python
L=../runs/oidmix.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"
B="--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256"
while read -r tag extra; do
  [ -z "$tag" ] && continue
  [ -f runs/oid/DONE_$tag ] && continue
  mkdir -p runs/oid/$tag
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      o=runs/oid/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      $PY setmodel.py --data set_$r.npz --out $o --seed $s $B --stream split --emb set_emb.npz $extra \
        > $o.log 2>&1 < /dev/null || { rc=$?; say "setmodel $tag $r $s rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
    done
  done
  touch runs/oid/DONE_$tag; say "done $tag"
done <<'CFG'
mix --oid oid_k100.npz,oid_k75.npz,oid_k50.npz --oid_eval oid_k75.npz,oid_k100.npz,oid_k50.npz
k100x --oid oid_k100.npz --oid_eval oid_k100.npz,oid_k75.npz,oid_k50.npz
k75x --oid oid_k75.npz --oid_eval oid_k75.npz,oid_k100.npz,oid_k50.npz
CFG
say "ALL_DONE"
