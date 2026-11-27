#!/bin/bash
# E-150: Second SeqAgg backbone on gpu5090 using Task-2-adapted oppid_g/best.pt trunk (zero val leakage!)
# Dumps K=96 own+opp to /mnt/seagate/aicup_go_task2_runs/t2dump_oppidg_{own,opp} (1.5TB free),
# trains gate (6,321-class) and full (7,903-class) SeqAgg, embeds own+opp, and trains SplitNet --oid_pool att!
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=4
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
DROOT=/mnt/seagate/aicup_go_task2_runs
L=runs/seqoid_oppidg.log
mkdir -p runs $DROOT
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

# 1. Dump own side (oppid_g trunk, K=96)
if [ ! -f $DROOT/t2dump_oppidg_own/dump_meta.json ]; then
  say "dump own start"
  $PY seqoid.py dump --data task2_seq.npz --init runs/oppid_g/best.pt --side own --embed_k 96 --out $DROOT/t2dump_oppidg_own >> $L 2>&1 < /dev/null || { rc=$?; say "dump own rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f $DROOT/t2dump_oppidg_own/dump_meta.json ] || { say "dump own paused"; exit 0; }
  say "dump own done"
fi

# 2. Train gate SeqAgg (6,321 classes) on oppid_g trunk
if [ ! -f runs/seqoid_og_g/train_done.json ]; then
  say "train seqoid_og_g start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump $DROOT/t2dump_oppidg_own \
    --no_val --no_tok --lr 3e-4 --w_lr 1e-3 --epochs 12 --out runs/seqoid_og_g >> $L 2>&1 < /dev/null || { rc=$?; say "train og_g rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/seqoid_og_g/train_done.json ] || { say "train og_g paused"; exit 0; }
  say "train seqoid_og_g done"
fi

# 3. Train full 7,903-class SeqAgg on oppid_g trunk
if [ ! -f runs/seqoid_og_f/train_done.json ]; then
  say "train seqoid_og_f start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump $DROOT/t2dump_oppidg_own \
    --no_tok --lr 3e-4 --w_lr 1e-3 --epochs 12 --out runs/seqoid_og_f >> $L 2>&1 < /dev/null || { rc=$?; say "train og_f rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/seqoid_og_f/train_done.json ] || { say "train og_f paused"; exit 0; }
  say "train seqoid_og_f done"
fi

# 4. Dump opp side (oppid_g trunk, K=96)
if [ ! -f $DROOT/t2dump_oppidg_opp/dump_meta.json ]; then
  say "dump opp start"
  $PY seqoid.py dump --data task2_seq.npz --init runs/oppid_g/best.pt --side opp --embed_k 96 --out $DROOT/t2dump_oppidg_opp >> $L 2>&1 < /dev/null || { rc=$?; say "dump opp rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f $DROOT/t2dump_oppidg_opp/dump_meta.json ] || { say "dump opp paused"; exit 0; }
  say "dump opp done"
fi

# 5. Embed own + opp for both models
for cfg in "seqoid_og_g --no_val" "seqoid_og_f "; do
  set -- $cfg
  run=$1; shift
  if [ ! -f runs/$run/pred_trall_opp_7.npz ]; then
    say "embed $run start"
    $PY seqoid.py embed --data task2_seq.npz --players task2_player.npy \
      --dump_own $DROOT/t2dump_oppidg_own --dump_opp $DROOT/t2dump_oppidg_opp "$@" --out runs/$run >> $L 2>&1 < /dev/null || { rc=$?; say "embed $run rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
    say "embed $run done"
  fi
done

# 6. Build --soft features and train SplitNet --oid_pool att (2-way parallel)
for kk in 100:1.0 75:0.75 50:0.5; do k=${kk%%:*}; kv=${kk##*:}
  [ -e setkfl/soid_ogg_k$k.npz ] || {
    $PY oppfeat.py --run runs/seqoid_og_g --keep $kv --soft --side opp --out setkfl/soid_ogg_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_ogg_tmp.npz setkfl/soid_ogg_k$k.npz || { say "oppfeat ogg k$k failed"; exit 1; }
  }
  [ -e setkfl/soid_ogf_k$k.npz ] || {
    $PY oppfeat.py --run runs/seqoid_og_f --keep $kv --soft --side opp --out setkfl/soid_ogf_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_ogf_tmp.npz setkfl/soid_ogf_k$k.npz || { say "oppfeat ogf k$k failed"; exit 1; }
  }
done

cd setkfl
L=../runs/seqoid_oppidg.log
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

run_group ogg_att75 --oid soid_ogg_k75.npz --oid_eval soid_ogg_k75.npz,soid_ogg_k100.npz,soid_ogg_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group ogf_att75 --oid soid_ogf_k75.npz --oid_eval soid_ogf_k75.npz,soid_ogf_k100.npz,soid_ogf_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group ogf_att100 --oid soid_ogf_k100.npz --oid_eval soid_ogf_k100.npz,soid_ogf_k75.npz,soid_ogf_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group ogf_attmix --oid soid_ogf_k100.npz,soid_ogf_k75.npz,soid_ogf_k50.npz --oid_eval soid_ogf_k75.npz,soid_ogf_k100.npz,soid_ogf_k50.npz --oid_stream opp --oid_pool att || exit 1

say "ALL_DONE"
