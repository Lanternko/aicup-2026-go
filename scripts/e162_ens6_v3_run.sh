#!/bin/bash
# E-162a (gpu5090-3): Ultimate SplitNet v3 on strongest 6-model kgid1 ensemble (soid_ens6_v3):
#   CSLS (0.30) + Rematch (0.48) + LOO EB H_all/H_hd/H_win + winlead_k8 (26d) + seqrank20 (20d) = 143 cols!
#   Trains 5 diverse groups (150 models): d128/d256 x opp/paired x k100/attmix!
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/e162_ens6_v3.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

RUNS="runs/seqoid_v2b_m03,runs/seqoid_v2s1_m03,runs/seqoid_v2s2_m03,runs/seqoid_v2s3_m03,runs/seqoid_v2b_f,runs/seqoid_v2_f"
for kk in 100:1.0 75:0.75 50:0.5; do
  k=${kk%%:*}; kv=${kk##*:}
  [ -f setkfl/soid_ens6_v3_k$k.npz ] || {
    say "build soid_ens6_v3_k$k start"
    $PY -u oppfeat_ens_v2.py --runs "$RUNS" --keep $kv --csls_alpha 0.30 --rematch_th 0.48 \
      --winlead setkfl/winlead_k8.npz --extra setkfl/seqrank20.npz \
      --out setkfl/soid_ens6_v3_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_ens6_v3_tmp.npz setkfl/soid_ens6_v3_k$k.npz || { say "build k$k failed"; exit 1; }
  }
done

cd setkfl
L=../runs/e162_ens6_v3.log
run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/e162_ens6_v3/DONE_$tag ] && return 0
  mkdir -p runs/e162_ens6_v3/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/e162_ens6_v3/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s --layers 0 --drop 0.3 --wd 0.01 --batch 256 --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/e162_ens6_v3/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/e162_ens6_v3/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group v3_att100_d128  --epochs 10 --steps 200 --d 128 --lr 3e-4 --oid soid_ens6_v3_k100.npz --oid_eval soid_ens6_v3_k100.npz,soid_ens6_v3_k75.npz,soid_ens6_v3_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group v3_pair100_d128 --epochs 10 --steps 200 --d 128 --lr 3e-4 --oid soid_ens6_v3_k100.npz --oid_eval soid_ens6_v3_k100.npz,soid_ens6_v3_k75.npz,soid_ens6_v3_k50.npz --oid_stream paired --oid_pool att || exit 1
run_group v3_att100_d256  --epochs 15 --steps 400 --d 256 --lr 3e-4 --oid soid_ens6_v3_k100.npz --oid_eval soid_ens6_v3_k100.npz,soid_ens6_v3_k75.npz,soid_ens6_v3_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group v3_pairmix_d256 --epochs 15 --steps 400 --d 256 --lr 3e-4 --oid soid_ens6_v3_k100.npz,soid_ens6_v3_k75.npz,soid_ens6_v3_k50.npz --oid_eval soid_ens6_v3_k100.npz,soid_ens6_v3_k75.npz,soid_ens6_v3_k50.npz --oid_stream paired --oid_pool att || exit 1
run_group v3_attmix_d256  --epochs 15 --steps 400 --d 256 --lr 3e-4 --oid soid_ens6_v3_k100.npz,soid_ens6_v3_k75.npz,soid_ens6_v3_k50.npz --oid_eval soid_ens6_v3_k100.npz,soid_ens6_v3_k75.npz,soid_ens6_v3_k50.npz --oid_stream opp --oid_pool att || exit 1

say "ALL_DONE"
