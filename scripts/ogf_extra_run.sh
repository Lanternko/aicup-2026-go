#!/bin/bash
# E-150b: Extra diversity on gpu5090 (oppid_g-SeqAgg mha4 + tf1 + concat with oppid_f).
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/seqoid_og_extra.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

for k in 100 75 50; do
  [ -e setkfl/soid_ogf_f_k$k.npz ] || {
    $PY - >> $L 2>&1 <<PYEOF && mv setkfl/soid_ogf_f_tmp.npz setkfl/soid_ogf_f_k$k.npz || { say "concat k$k failed"; exit 1; }
import numpy as np
a, b = np.load("setkfl/soid_ogf_k$k.npz"), np.load("setkfl/oid2f_k$k.npz")
np.savez("setkfl/soid_ogf_f_tmp.npz", **{n: np.hstack([a[n], b[n]]) for n in a.files if n.endswith(("_E", "_E_f0", "_E_f1"))})
print("concat ogf+f k$k", np.load("setkfl/soid_ogf_f_tmp.npz")["tr_E"].shape, flush=True)
PYEOF
  }
done

cd setkfl
L=../runs/seqoid_og_extra.log
B="--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256"
run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/seqoid_og/DONE_$tag ] && return 0
  mkdir -p runs/seqoid_og/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/seqoid_og/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s $B --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/seqoid_og/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/seqoid_og/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group ogf_mha4_75 --oid soid_ogf_k75.npz --oid_eval soid_ogf_k75.npz,soid_ogf_k100.npz,soid_ogf_k50.npz --oid_stream opp --oid_pool mha4 || exit 1
run_group ogf_tf1_75 --oid soid_ogf_k75.npz --oid_eval soid_ogf_k75.npz,soid_ogf_k100.npz,soid_ogf_k50.npz --oid_stream opp --oid_pool tf1 || exit 1
run_group ogf_f_attmix --oid soid_ogf_f_k100.npz,soid_ogf_f_k75.npz,soid_ogf_f_k50.npz --oid_eval soid_ogf_f_k75.npz,soid_ogf_f_k100.npz,soid_ogf_f_k50.npz --oid_stream opp --oid_pool att || exit 1

say "ALL_DONE"
