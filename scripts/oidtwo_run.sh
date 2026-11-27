#!/bin/bash
# E-145 第四輪：(1) 第二個辨識模型 g2（g 續訓 3 epoch）對全部訓練盤輸出對手側嵌入，做 soft 特徵 oid3_k*；
#   (2) 兩個模型的特徵接在一起 oidc_k*（112 維）。組別：c75opp（兩模型特徵、對手路）、smixopp（g 的 soft 特徵、三種比例混合、對手路）。
#   3 配方 × 10 seed，輸出 setkfl/runs/oid/<組>/；log runs/oidtwo.log，結尾 ALL_DONE。可接續。
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=4
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/oidtwo.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"
$PY oppid.py predict --data task2_seq.npz --players task2_player.npy --no_val --out runs/oppid_g2 \
  --sets trall_opp_0,trall_opp_1,trall_opp_2,trall_opp_3,trall_opp_4,trall_opp_5,trall_opp_6,trall_opp_7 >> $L 2>&1 < /dev/null \
  || { rc=$?; say "predict rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
for kk in 100:1.0 75:0.75 50:0.5; do k=${kk%%:*}
  [ -e setkfl/oid2_k$k.npz ] || { $PY oppfeat.py --run runs/oppid_g --keep ${kk##*:} --soft --out setkfl/oid2_tmp.npz >> $L 2>&1 < /dev/null && mv setkfl/oid2_tmp.npz setkfl/oid2_k$k.npz || { say "oppfeat g k$k failed"; exit 1; }; }
  [ -e setkfl/oid3_k$k.npz ] || { $PY oppfeat.py --run runs/oppid_g2 --keep ${kk##*:} --soft --out setkfl/oid3_tmp.npz >> $L 2>&1 < /dev/null && mv setkfl/oid3_tmp.npz setkfl/oid3_k$k.npz || { say "oppfeat g2 k$k failed"; exit 1; }; }
  [ -e setkfl/oidc_k$k.npz ] || { $PY - >> $L 2>&1 <<PYEOF && mv setkfl/oidc_tmp.npz setkfl/oidc_k$k.npz || { say "concat k$k failed"; exit 1; }
import numpy as np
a, b = np.load("setkfl/oid2_k$k.npz"), np.load("setkfl/oid3_k$k.npz")
np.savez("setkfl/oidc_tmp.npz", **{n: np.hstack([a[n], b[n]]) for n in a.files if n.endswith(("_E", "_E_f0", "_E_f1"))})
print("concat k$k", np.load("setkfl/oidc_tmp.npz")["tr_E"].shape, flush=True)
PYEOF
  }
done
cd setkfl
L=../runs/oidtwo.log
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
c75opp --oid oidc_k75.npz --oid_eval oidc_k75.npz,oidc_k100.npz,oidc_k50.npz --oid_stream opp
smixopp --oid oid2_k100.npz,oid2_k75.npz,oid2_k50.npz --oid_eval oid2_k75.npz,oid2_k100.npz,oid2_k50.npz --oid_stream opp
CFG
say "ALL_DONE"
