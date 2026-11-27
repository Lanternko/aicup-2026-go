#!/bin/bash
# E-148: Fast 4-way parallel SplitNet pooling/architecture sweep on oid2 (56-d) + P2 prototype-expanded oppid_g!
# Uses 4 parallel setmodel workers on gpu5090 (~4 GB VRAM, ~70-85% GPU util) so each 30-model group finishes in ~10 min.
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2/setkfl
PY=~/venvs/gtzan/bin/python
L=../runs/oidp4.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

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
    touch runs/oid/DONE_$tag
    say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"
    return 1
  fi
}

run_group attmixopp --oid oid2_k100.npz,oid2_k75.npz,oid2_k50.npz --oid_eval oid2_k75.npz,oid2_k100.npz,oid2_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group attmax75opp --oid oid2_k75.npz --oid_eval oid2_k75.npz,oid2_k100.npz,oid2_k50.npz --oid_stream opp --oid_pool attmax || exit 1
run_group mha4_75opp --oid oid2_k75.npz --oid_eval oid2_k75.npz,oid2_k100.npz,oid2_k50.npz --oid_stream opp --oid_pool mha4 || exit 1
run_group tf1_75opp --oid oid2_k75.npz --oid_eval oid2_k75.npz,oid2_k100.npz,oid2_k50.npz --oid_stream opp --oid_pool tf1 || exit 1
run_group mha4_mix --oid oid2_k100.npz,oid2_k75.npz,oid2_k50.npz --oid_eval oid2_k75.npz,oid2_k100.npz,oid2_k50.npz --oid_stream opp --oid_pool mha4 || exit 1
run_group tf1_mix --oid oid2_k100.npz,oid2_k75.npz,oid2_k50.npz --oid_eval oid2_k75.npz,oid2_k100.npz,oid2_k50.npz --oid_stream opp --oid_pool tf1 || exit 1

say "ALL_DONE"
