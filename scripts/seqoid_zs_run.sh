#!/bin/bash
# E-152: 5-model ZERO-SHOT 44k-Fox SeqAgg v2/v2b ensemble (zero training overfitting, ~40%+ top-1 on 7,903 classes!)
# Runs in ~5 min embed + ~1h SplitNet on gpu5090-3 right after 3-430_go_seqoid-v2!
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/seqoid_zs.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

CKPTS="runs/seqagg_v2b_44k_s0_fullft/best.pt,runs/seqagg_v2_44k_s0_fullft/best.pt,runs/seqagg_v2_44k_s1_fullft/best.pt,runs/seqagg_v2_44k_s2_fullft/best.pt,runs/seqagg_v2_44k_s3m03/best.pt"

# 1. Zero-shot 5-model ensemble for 6,321-class gate (honest CV) and 7,903-class full (submission!)
if [ ! -f runs/seqoid_zs5_g/pred_trall_opp_7.npz ]; then
  say "zs5 gate start"
  $PY seqoid_zs.py --ckpts "$CKPTS" --no_val --out runs/seqoid_zs5_g >> $L 2>&1 < /dev/null || { say "zs5_g failed"; exit 1; }
  say "zs5 gate done"
fi

if [ ! -f runs/seqoid_zs5_f/pred_trall_opp_7.npz ]; then
  say "zs5 full 7903 start"
  $PY seqoid_zs.py --ckpts "$CKPTS" --out runs/seqoid_zs5_f >> $L 2>&1 < /dev/null || { say "zs5_f failed"; exit 1; }
  say "zs5 full 7903 done"
fi

# 2. Build --soft features for zs5_g and zs5_f
for kk in 100:1.0 75:0.75 50:0.5; do k=${kk%%:*}; kv=${kk##*:}
  [ -e setkfl/soid_zs5g_k$k.npz ] || {
    $PY oppfeat.py --run runs/seqoid_zs5_g --keep $kv --soft --side opp --out setkfl/soid_zs5g_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_zs5g_tmp.npz setkfl/soid_zs5g_k$k.npz || { say "oppfeat zs5g k$k failed"; exit 1; }
  }
  [ -e setkfl/soid_zs5f_k$k.npz ] || {
    $PY oppfeat.py --run runs/seqoid_zs5_f --keep $kv --soft --side opp --out setkfl/soid_zs5f_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_zs5f_tmp.npz setkfl/soid_zs5f_k$k.npz || { say "oppfeat zs5f k$k failed"; exit 1; }
  }
done

# 3. Train SplitNet groups (2-way parallel)
cd setkfl
L=../runs/seqoid_zs.log
B="--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256"
run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/seqoid_zs/DONE_$tag ] && return 0
  mkdir -p runs/seqoid_zs/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/seqoid_zs/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s $B --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/seqoid_zs/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/seqoid_zs/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group zs5g_att75 --oid soid_zs5g_k75.npz --oid_eval soid_zs5g_k75.npz,soid_zs5g_k100.npz,soid_zs5g_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group zs5f_att75 --oid soid_zs5f_k75.npz --oid_eval soid_zs5f_k75.npz,soid_zs5f_k100.npz,soid_zs5f_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group zs5f_att100 --oid soid_zs5f_k100.npz --oid_eval soid_zs5f_k100.npz,soid_zs5f_k75.npz,soid_zs5f_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group zs5f_attmix --oid soid_zs5f_k100.npz,soid_zs5f_k75.npz,soid_zs5f_k50.npz --oid_eval soid_zs5f_k75.npz,soid_zs5f_k100.npz,soid_zs5f_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group zs5f_mha4 --oid soid_zs5f_k75.npz --oid_eval soid_zs5f_k75.npz,soid_zs5f_k100.npz,soid_zs5f_k50.npz --oid_stream opp --oid_pool mha4 || exit 1

say "ALL_DONE"
