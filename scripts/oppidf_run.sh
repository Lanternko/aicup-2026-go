#!/bin/bash
# P2 (E-149): Full 7,903-class oppid_f (+1,470 val players in test gallery, +23% coverage!)
# Runs trall_opp_0..7 one part at a time (resumable, ~10 min/part on gpu5090), builds --soft features,
# and trains SplitNet (--oid_pool att + mha4) with 2-way parallelism.
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=4
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/oppidf.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

for j in 0 1 2 3 4 5 6 7; do
  [ -f runs/oppid_f/pred_trall_opp_$j.npz ] && continue
  say "predict trall_opp_$j start"
  $PY oppid.py predict --data task2_seq.npz --players task2_player.npy --out runs/oppid_f \
    --sets trall_opp_$j >> $L 2>&1 < /dev/null || { rc=$?; say "predict $j rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  say "predict trall_opp_$j done"
done

for kk in 100:1.0 75:0.75; do k=${kk%%:*}; kv=${kk##*:}
  [ -e setkfl/oid2f_k$k.npz ] || {
    say "oppfeat f k$k start"
    $PY oppfeat.py --run runs/oppid_f --keep $kv --soft --out setkfl/oid2f_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/oid2f_tmp.npz setkfl/oid2f_k$k.npz || { say "oppfeat f k$k failed"; exit 1; }
  }
done

cd setkfl
L=../runs/oppidf.log
B="--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256"
run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/oid/DONE_$tag ] && return 0
  mkdir -p runs/oid/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/oid/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s $B --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/oid/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/oid/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group f_att75opp --oid oid2f_k75.npz --oid_eval oid2f_k75.npz,oid2f_k100.npz --oid_stream opp --oid_pool att || exit 1
run_group f_mha4_75opp --oid oid2f_k75.npz --oid_eval oid2f_k75.npz,oid2f_k100.npz --oid_stream opp --oid_pool mha4 || exit 1
run_group f_att100opp --oid oid2f_k100.npz --oid_eval oid2f_k100.npz,oid2f_k75.npz --oid_stream opp --oid_pool att || exit 1

say "ALL_DONE"
