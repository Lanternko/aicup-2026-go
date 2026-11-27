#!/bin/bash
# P3 (E-147): SplitNet attention pooling (--oid_pool att) + rich full-gallery oppfeat (--rich) on gpu5090.
# Runs right after go_oidtwo; 3 recipes x 10 seeds per group, resumable per run (gq --pause checkpoint).
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=4
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/oidp3.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

for kk in 100:1.0 75:0.75 50:0.5; do k=${kk%%:*}
  [ -e setkfl/oidr_k$k.npz ] || {
    $PY oppfeat.py --run runs/oppid_g --keep ${kk##*:} --rich --out setkfl/oidr_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/oidr_tmp.npz setkfl/oidr_k$k.npz || { say "oppfeat rich k$k failed"; exit 1; }
  }
done

cd setkfl
L=../runs/oidp3.log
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
att75opp --oid oid2_k75.npz --oid_eval oid2_k75.npz,oid2_k100.npz,oid2_k50.npz --oid_stream opp --oid_pool att
rich75opp --oid oidr_k75.npz --oid_eval oidr_k75.npz,oidr_k100.npz,oidr_k50.npz --oid_stream opp --oid_pool mean
richatt75opp --oid oidr_k75.npz --oid_eval oidr_k75.npz,oidr_k100.npz,oidr_k50.npz --oid_stream opp --oid_pool att
richattmix --oid oidr_k100.npz,oidr_k75.npz,oidr_k50.npz --oid_eval oidr_k75.npz,oidr_k100.npz,oidr_k50.npz --oid_stream opp --oid_pool att
CFG
say "ALL_DONE"
