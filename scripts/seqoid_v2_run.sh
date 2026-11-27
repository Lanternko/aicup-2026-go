#!/bin/bash
# E-151: SeqAgg v2 (d=384, L=6, att4, geo) & v2b (d=512, L=6, att8, geo) initialized from 44,371-Fox-account
# Task 1 checkpoints on gpu5090-3! Reuses existing t2dump_{own,opp} (0 dump time!).
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/seqoid_v2.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

# 1. Gate 6,321-class SeqAgg v2b (honest CV vs sft_att 0.7847)
if [ ! -f runs/seqoid_v2b_g/train_done.json ]; then
  say "train seqoid_v2b_g start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump runs/t2dump_own \
    --no_val --no_tok --d 512 --layers 6 --att_heads 8 --geo --bs 384 \
    --init runs/seqagg_v2b_44k_s0_fullft/best.pt --lr 5e-5 --w_lr 5e-4 --epochs 8 \
    --out runs/seqoid_v2b_g >> $L 2>&1 < /dev/null || { rc=$?; say "train v2b_g rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/seqoid_v2b_g/train_done.json ] || { say "train v2b_g paused"; exit 0; }
  say "train seqoid_v2b_g done"
fi

# 2. Full 7,903-class SeqAgg v2b (d=512, L=6, att8, geo)
if [ ! -f runs/seqoid_v2b_f/train_done.json ]; then
  say "train seqoid_v2b_f start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump runs/t2dump_own \
    --no_tok --d 512 --layers 6 --att_heads 8 --geo --bs 384 \
    --init runs/seqagg_v2b_44k_s0_fullft/best.pt --lr 5e-5 --w_lr 5e-4 --epochs 8 \
    --out runs/seqoid_v2b_f >> $L 2>&1 < /dev/null || { rc=$?; say "train v2b_f rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/seqoid_v2b_f/train_done.json ] || { say "train v2b_f paused"; exit 0; }
  say "train seqoid_v2b_f done"
fi

# 3. Full 7,903-class SeqAgg v2 (d=384, L=6, att4, geo)
if [ ! -f runs/seqoid_v2_f/train_done.json ]; then
  say "train seqoid_v2_f start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump runs/t2dump_own \
    --no_tok --d 384 --layers 6 --att_heads 4 --geo --bs 512 \
    --init runs/seqagg_v2_44k_s0_fullft/best.pt --lr 5e-5 --w_lr 5e-4 --epochs 8 \
    --out runs/seqoid_v2_f >> $L 2>&1 < /dev/null || { rc=$?; say "train v2_f rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/seqoid_v2_f/train_done.json ] || { say "train v2_f paused"; exit 0; }
  say "train seqoid_v2_f done"
fi

# 4. Embed opp (and ho) for all three models
for cfg in "seqoid_v2b_g --no_val" "seqoid_v2b_f " "seqoid_v2_f "; do
  set -- $cfg
  run=$1; shift
  if [ ! -f runs/$run/pred_trall_opp_7.npz ]; then
    say "embed $run start"
    $PY seqoid.py embed --data task2_seq.npz --players task2_player.npy \
      --dump_own runs/t2dump_own --dump_opp runs/t2dump_opp \
      --sets ho,valq_opp,test_opp,trall_opp_0,trall_opp_1,trall_opp_2,trall_opp_3,trall_opp_4,trall_opp_5,trall_opp_6,trall_opp_7 \
      "$@" --out runs/$run >> $L 2>&1 < /dev/null || { rc=$?; say "embed $run rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
    say "embed $run done"
  fi
done

# 5. Build --soft features + 3-model concat (v2b_f + v2_f + seqoid_f_ft)
for kk in 100:1.0 75:0.75 50:0.5; do k=${kk%%:*}; kv=${kk##*:}
  [ -e setkfl/soid_v2bg_k$k.npz ] || {
    $PY oppfeat.py --run runs/seqoid_v2b_g --keep $kv --soft --side opp --out setkfl/soid_v2bg_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_v2bg_tmp.npz setkfl/soid_v2bg_k$k.npz || { say "oppfeat v2bg k$k failed"; exit 1; }
  }
  [ -e setkfl/soid_v2bf_k$k.npz ] || {
    $PY oppfeat.py --run runs/seqoid_v2b_f --keep $kv --soft --side opp --out setkfl/soid_v2bf_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_v2bf_tmp.npz setkfl/soid_v2bf_k$k.npz || { say "oppfeat v2bf k$k failed"; exit 1; }
  }
  [ -e setkfl/soid_v2f_k$k.npz ] || {
    $PY oppfeat.py --run runs/seqoid_v2_f --keep $kv --soft --side opp --out setkfl/soid_v2f_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_v2f_tmp.npz setkfl/soid_v2f_k$k.npz || { say "oppfeat v2f k$k failed"; exit 1; }
  }
  [ -e setkfl/soid_tri_k$k.npz ] || {
    $PY - >> $L 2>&1 <<PYEOF && mv setkfl/soid_tri_tmp.npz setkfl/soid_tri_k$k.npz || { say "concat tri k$k failed"; exit 1; }
import numpy as np
a, b, c = np.load("setkfl/soid_v2bf_k$k.npz"), np.load("setkfl/soid_v2f_k$k.npz"), np.load("setkfl/soid_full_k$k.npz")
np.savez("setkfl/soid_tri_tmp.npz", **{n: np.hstack([a[n], b[n], c[n]]) for n in a.files if n.endswith(("_E", "_E_f0", "_E_f1"))})
print("concat tri k$k", np.load("setkfl/soid_tri_tmp.npz")["tr_E"].shape, flush=True)
PYEOF
  }
done

# 6. Train SplitNet groups (2-way parallel)
cd setkfl
L=../runs/seqoid_v2.log
B="--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256"
run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/seqoid_v2/DONE_$tag ] && return 0
  mkdir -p runs/seqoid_v2/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/seqoid_v2/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s $B --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/seqoid_v2/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/seqoid_v2/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group v2bg_att75 --oid soid_v2bg_k75.npz --oid_eval soid_v2bg_k75.npz,soid_v2bg_k100.npz,soid_v2bg_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group v2bf_attmix --oid soid_v2bf_k100.npz,soid_v2bf_k75.npz,soid_v2bf_k50.npz --oid_eval soid_v2bf_k75.npz,soid_v2bf_k100.npz,soid_v2bf_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group v2bf_mha4 --oid soid_v2bf_k75.npz --oid_eval soid_v2bf_k75.npz,soid_v2bf_k100.npz,soid_v2bf_k50.npz --oid_stream opp --oid_pool mha4 || exit 1
run_group tri_attmix --oid soid_tri_k100.npz,soid_tri_k75.npz,soid_tri_k50.npz --oid_eval soid_tri_k75.npz,soid_tri_k100.npz,soid_tri_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group tri_mha4 --oid soid_tri_k75.npz --oid_eval soid_tri_k75.npz,soid_tri_k100.npz,soid_tri_k50.npz --oid_stream opp --oid_pool mha4 || exit 1

say "ALL_DONE"
