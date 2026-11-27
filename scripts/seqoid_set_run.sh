#!/bin/bash
# P1+P2+P3 downstream (E-146b): build clean --soft (56-d) features from seqoid_g_ft / seqoid_g_scr / seqoid_f_ft (7,903 classes)
# and train SplitNet (--oid_pool att / mha4) with 2-way parallelism on gpu5090-3 right after 3-390_go_seqoidr completes.
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/seqoid_set.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

# 1. Build --soft (56-d) features for gate models (6,321 classes, honest CV) + full 7,903-class model (P2)
for kk in 100:1.0 75:0.75 50:0.5; do k=${kk%%:*}; kv=${kk##*:}
  [ -e setkfl/soid_ft_k$k.npz ] || {
    $PY oppfeat.py --run runs/seqoid_g_ft --keep $kv --soft --side opp --out setkfl/soid_ft_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_ft_tmp.npz setkfl/soid_ft_k$k.npz || { say "oppfeat ft k$k failed"; exit 1; }
  }
  [ -e setkfl/soid_scr_k$k.npz ] || {
    $PY oppfeat.py --run runs/seqoid_g_scr --keep $kv --soft --side opp --out setkfl/soid_scr_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_scr_tmp.npz setkfl/soid_scr_k$k.npz || { say "oppfeat scr k$k failed"; exit 1; }
  }
  [ -e setkfl/soid_own_k$k.npz ] || {
    $PY oppfeat.py --run runs/seqoid_g_ft --keep $kv --soft --side own --out setkfl/soid_own_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_own_tmp.npz setkfl/soid_own_k$k.npz || { say "oppfeat own k$k failed"; exit 1; }
  }
  [ -e setkfl/soid_full_k$k.npz ] || {
    $PY oppfeat.py --run runs/seqoid_f_ft --keep $kv --soft --side opp --out setkfl/soid_full_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_full_tmp.npz setkfl/soid_full_k$k.npz || { say "oppfeat full k$k failed"; exit 1; }
  }
  [ -e setkfl/soid_both_k$k.npz ] || {
    $PY - >> $L 2>&1 <<PYEOF && mv setkfl/soid_both_tmp.npz setkfl/soid_both_k$k.npz || { say "concat both k$k failed"; exit 1; }
import numpy as np
a, b = np.load("setkfl/soid_ft_k$k.npz"), np.load("setkfl/soid_scr_k$k.npz")
np.savez("setkfl/soid_both_tmp.npz", **{n: np.hstack([a[n], b[n]]) for n in a.files if n.endswith(("_E", "_E_f0", "_E_f1"))})
print("concat both k$k", np.load("setkfl/soid_both_tmp.npz")["tr_E"].shape, flush=True)
PYEOF
  }
  [ -e setkfl/soid_ftown_k$k.npz ] || {
    $PY - >> $L 2>&1 <<PYEOF && mv setkfl/soid_ftown_tmp.npz setkfl/soid_ftown_k$k.npz || { say "concat ftown k$k failed"; exit 1; }
import numpy as np
a, b = np.load("setkfl/soid_ft_k$k.npz"), np.load("setkfl/soid_own_k$k.npz")
np.savez("setkfl/soid_ftown_tmp.npz", **{n: np.hstack([a[n], b[n]]) for n in a.files if n.endswith(("_E", "_E_f0", "_E_f1"))})
print("concat ftown k$k", np.load("setkfl/soid_ftown_tmp.npz")["tr_E"].shape, flush=True)
PYEOF
  }
done

cd setkfl
L=../runs/seqoid_set.log
B="--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256"

run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/seqoid_set/DONE_$tag ] && return 0
  mkdir -p runs/seqoid_set/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/seqoid_set/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s $B --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/seqoid_set/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/seqoid_set/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

# Honest 6,321-class gate benchmark first (apples-to-apples CV vs att75opp 0.7779)
run_group sft_att --oid soid_ft_k75.npz --oid_eval soid_ft_k75.npz,soid_ft_k100.npz,soid_ft_k50.npz --oid_stream opp --oid_pool att || exit 1

# Full 7,903-class SeqAgg models (P1+P2 combined for t2_26 submission!)
run_group sf_att75opp --oid soid_full_k75.npz --oid_eval soid_full_k75.npz,soid_full_k100.npz,soid_full_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group sf_att100opp --oid soid_full_k100.npz --oid_eval soid_full_k100.npz,soid_full_k75.npz,soid_full_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group sf_attmixopp --oid soid_full_k100.npz,soid_full_k75.npz,soid_full_k50.npz --oid_eval soid_full_k75.npz,soid_full_k100.npz,soid_full_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group sf_mha4_75opp --oid soid_full_k75.npz --oid_eval soid_full_k75.npz,soid_full_k100.npz,soid_full_k50.npz --oid_stream opp --oid_pool mha4 || exit 1

# Additional 6,321-class ablations (mix, dual-model, own-side)
run_group sft_mix_att --oid soid_ft_k100.npz,soid_ft_k75.npz,soid_ft_k50.npz --oid_eval soid_ft_k75.npz,soid_ft_k100.npz,soid_ft_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group sboth_att --oid soid_both_k75.npz --oid_eval soid_both_k75.npz,soid_both_k100.npz,soid_both_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group sftown_att --oid soid_ftown_k75.npz --oid_eval soid_ftown_k75.npz,soid_ftown_k100.npz,soid_ftown_k50.npz --oid_stream opp --oid_pool att || exit 1

say "ALL_DONE"
