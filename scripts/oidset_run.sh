#!/bin/bash
# E-145 對手辨識結果當集合模型的輸入（使用者 11-20「結果出來後決定下一個 GPU 實驗，不用問我」）。
#   (1) 閘門版 g 對全部訓練盤的對手側輸出嵌入（8 份，每份寫完才算，可接續）；
#   (2) oppfeat.py 做三份特徵（保留類別比例 1.0／0.75／0.5，對應 f≈0.80／0.60／0.40；測試盤一律用全部類別）；
#   (3) 每份特徵 × 3 配方 × 10 seed 訓練集合模型（設定同 ens30／hp base），輸出 setkfl/runs/oid/<組>/…/pred.npz。
#   對照組是 setkfl/runs/hp/base（同環境、不加特徵的 30 個成員）。log runs/oidset.log，結尾 ALL_DONE。
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=4
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/oidset.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"
$PY oppid.py predict --data task2_seq.npz --players task2_player.npy --no_val --out runs/oppid_g \
  --sets trall_opp_0,trall_opp_1,trall_opp_2,trall_opp_3,trall_opp_4,trall_opp_5,trall_opp_6,trall_opp_7 >> $L 2>&1 < /dev/null \
  || { rc=$?; say "predict rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
for kk in 100:1.0 75:0.75 50:0.5; do k=${kk%%:*}
  [ -e setkfl/oid_k$k.npz ] && continue
  $PY oppfeat.py --run runs/oppid_g --keep ${kk##*:} --out setkfl/oid_tmp.npz >> $L 2>&1 < /dev/null || { say "oppfeat k$k failed"; exit 1; }
  mv setkfl/oid_tmp.npz setkfl/oid_k$k.npz
done
cd setkfl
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
k75 --oid oid_k75.npz
k50 --oid oid_k50.npz
k100 --oid oid_k100.npz
k75opp --oid oid_k75.npz --oid_stream opp
CFG
say "ALL_DONE"
