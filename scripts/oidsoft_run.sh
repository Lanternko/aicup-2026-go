#!/bin/bash
# E-145 第三輪：(1) oppfeat --soft（最近 10 個類別的 cos 加權段位直方圖，56 維）；(2) 特徵併入對手那一路（第一輪 k75opp 的提示）。
#   s75：soft 特徵、第三路；s75opp：soft 特徵、對手路；mixopp：原 32 維、三種比例混合、對手路。每個成員輸出三種驗證比例的 val_logp_<檔名>。
#   3 配方 × 10 seed，輸出 setkfl/runs/oid/<組>/；log runs/oidsoft.log，結尾 ALL_DONE。可接續（特徵檔、每個成員都先查有沒有做完）。
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=4
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/oidsoft.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"
for kk in 100:1.0 75:0.75 50:0.5; do k=${kk%%:*}
  [ -e setkfl/oid2_k$k.npz ] && continue
  $PY oppfeat.py --run runs/oppid_g --keep ${kk##*:} --soft --out setkfl/oid2_tmp.npz >> $L 2>&1 < /dev/null || { say "oppfeat k$k failed"; exit 1; }
  mv setkfl/oid2_tmp.npz setkfl/oid2_k$k.npz
done
cd setkfl
L=../runs/oidsoft.log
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
s75 --oid oid2_k75.npz --oid_eval oid2_k75.npz,oid2_k100.npz,oid2_k50.npz
s75opp --oid oid2_k75.npz --oid_eval oid2_k75.npz,oid2_k100.npz,oid2_k50.npz --oid_stream opp
mixopp --oid oid_k100.npz,oid_k75.npz,oid_k50.npz --oid_eval oid_k75.npz,oid_k100.npz,oid_k50.npz --oid_stream opp
CFG
say "ALL_DONE"
