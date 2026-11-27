#!/bin/bash
# E-157 (gpu5090-3): Direct SeqAgg-Rank (2-fold OOF 4-layer Transformer over K=96 own+opp positions -> 20-d rank logits)
# concatenated onto soid_ens6, then tested inside SplitNet (--oid_pool att + expscore + d=256)!
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/seqrank.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

[ -f setkfl/seqrank20.npz ] || {
  say "seqrank train start"
  $PY seqrank.py --epochs 6 --out runs/seqrank >> $L 2>&1 < /dev/null || { say "seqrank failed"; exit 1; }
  say "seqrank train done"
}

for k in 100 75 50; do
  [ -e setkfl/soid_ens6_sr_k$k.npz ] || {
    $PY - >> $L 2>&1 <<PYEOF && mv setkfl/soid_ens6_sr_tmp.npz setkfl/soid_ens6_sr_k$k.npz || { say "concat sr k$k failed"; exit 1; }
import numpy as np
a, b = np.load("setkfl/soid_ens6_k$k.npz"), np.load("setkfl/seqrank20.npz")
np.savez("setkfl/soid_ens6_sr_tmp.npz", **{n: np.hstack([a[n], b[n]]) for n in a.files if n.endswith(("_E", "_E_f0", "_E_f1"))})
print("concat ens6+sr k$k", np.load("setkfl/soid_ens6_sr_tmp.npz")["tr_E"].shape, flush=True)
PYEOF
  }
done

cd setkfl
L=../runs/seqrank.log
run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/seqrank_set/DONE_$tag ] && return 0
  mkdir -p runs/seqrank_set/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/seqrank_set/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s --layers 0 --drop 0.3 --wd 0.01 --batch 256 --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/seqrank_set/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/seqrank_set/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group sr_ens6_att100 --epochs 10 --steps 200 --d 128 --lr 3e-4 --oid soid_ens6_sr_k100.npz --oid_eval soid_ens6_sr_k100.npz,soid_ens6_sr_k75.npz,soid_ens6_sr_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group sr_ens6_attmix --epochs 10 --steps 200 --d 128 --lr 3e-4 --oid soid_ens6_sr_k100.npz,soid_ens6_sr_k75.npz,soid_ens6_sr_k50.npz --oid_eval soid_ens6_sr_k75.npz,soid_ens6_sr_k100.npz,soid_ens6_sr_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group sr_d256_st400  --epochs 15 --steps 400 --d 256 --lr 3e-4 --oid soid_ens6_sr_k100.npz,soid_ens6_sr_k75.npz,soid_ens6_sr_k50.npz --oid_eval soid_ens6_sr_k75.npz,soid_ens6_sr_k100.npz,soid_ens6_sr_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group sr_expscore    --epochs 15 --steps 400 --d 256 --lr 3e-4 --loss expscore --oid soid_ens6_sr_k100.npz,soid_ens6_sr_k75.npz,soid_ens6_sr_k50.npz --oid_eval soid_ens6_sr_k75.npz,soid_ens6_sr_k100.npz,soid_ens6_sr_k50.npz --oid_stream opp --oid_pool att || exit 1

say "ALL_DONE"
