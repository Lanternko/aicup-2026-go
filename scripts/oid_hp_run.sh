#!/bin/bash
# E-158 (gpu5090): SplitNet capacity + ordinal/expected-score loss sweep WITH oid features (on soid_fp)!
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2/setkfl
PY=~/venvs/gtzan/bin/python
L=../runs/oid_hp.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/oid_hp/DONE_$tag ] && return 0
  mkdir -p runs/oid_hp/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/oid_hp/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s --layers 0 --drop 0.3 --wd 0.01 --batch 256 --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/oid_hp/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/oid_hp/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group fp_d256_st400 --epochs 15 --steps 400 --d 256 --lr 3e-4 --oid soid_fp_k100.npz --oid_eval soid_fp_k100.npz,soid_fp_k75.npz,soid_fp_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group fp_expscore   --epochs 10 --steps 200 --d 128 --lr 3e-4 --loss expscore --oid soid_fp_k100.npz --oid_eval soid_fp_k100.npz,soid_fp_k75.npz,soid_fp_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group fp_sord       --epochs 10 --steps 200 --d 128 --lr 3e-4 --loss sord     --oid soid_fp_k100.npz --oid_eval soid_fp_k100.npz,soid_fp_k75.npz,soid_fp_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group fp_d256_exp   --epochs 15 --steps 400 --d 256 --lr 3e-4 --loss expscore --oid soid_fp_k100.npz,soid_fp_k75.npz,soid_fp_k50.npz --oid_eval soid_fp_k75.npz,soid_fp_k100.npz,soid_fp_k50.npz --oid_stream opp --oid_pool att || exit 1

say "ALL_DONE"
