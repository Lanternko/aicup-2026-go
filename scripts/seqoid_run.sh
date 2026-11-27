#!/bin/bash
# P1+P2 (E-146): Task 2 kgid1 K=96 dump (own + opp) -> SeqAgg opponent ID (gate ft/scr + final 7903-class ft) -> embed.
# Resumable (gq --pause checkpoint): every step checks its completion sentinel before advancing.
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=4
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/seqoid.log
mkdir -p runs
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

# 1. Dump own side (all 973,579 rows, K=96)
if [ ! -f runs/t2dump_own/dump_meta.json ]; then
  say "dump own start"
  $PY seqoid.py dump --data task2_seq.npz --init runs/kgid1/best.pt --side own --embed_k 96 --out runs/t2dump_own >> $L 2>&1 < /dev/null || { rc=$?; say "dump own rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/t2dump_own/dump_meta.json ] || { say "dump own paused"; exit 0; }
  say "dump own done"
fi

# 2. Train gate SeqAgg (6,433 classes) initialized from Task 1 seqagg_fox13k
if [ ! -f runs/seqoid_g_ft/train_done.json ]; then
  say "train seqoid_g_ft start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump runs/t2dump_own \
    --no_val --no_tok --init runs/seqagg_fox13k/best.pt --lr 1e-4 --w_lr 1e-3 --epochs 12 --out runs/seqoid_g_ft >> $L 2>&1 < /dev/null || { rc=$?; say "train g_ft rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/seqoid_g_ft/train_done.json ] || { say "train g_ft paused"; exit 0; }
  say "train seqoid_g_ft done"
fi

# 3. Train gate SeqAgg (6,433 classes) from scratch (ablation + ensemble diversity)
if [ ! -f runs/seqoid_g_scr/train_done.json ]; then
  say "train seqoid_g_scr start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump runs/t2dump_own \
    --no_val --no_tok --lr 3e-4 --w_lr 1e-3 --epochs 12 --out runs/seqoid_g_scr >> $L 2>&1 < /dev/null || { rc=$?; say "train g_scr rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/seqoid_g_scr/train_done.json ] || { say "train g_scr paused"; exit 0; }
  say "train seqoid_g_scr done"
fi

# 4. Train full 7,903-class SeqAgg (P2: +1,470 val players in test gallery)
if [ ! -f runs/seqoid_f_ft/train_done.json ]; then
  say "train seqoid_f_ft start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump runs/t2dump_own \
    --no_tok --init runs/seqagg_fox13k/best.pt --lr 1e-4 --w_lr 1e-3 --epochs 12 --out runs/seqoid_f_ft >> $L 2>&1 < /dev/null || { rc=$?; say "train f_ft rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/seqoid_f_ft/train_done.json ] || { say "train f_ft paused"; exit 0; }
  say "train seqoid_f_ft done"
fi

# 5. Dump opp side (train + valq + test rows, K=96)
if [ ! -f runs/t2dump_opp/dump_meta.json ]; then
  say "dump opp start"
  $PY seqoid.py dump --data task2_seq.npz --init runs/kgid1/best.pt --side opp --embed_k 96 --out runs/t2dump_opp >> $L 2>&1 < /dev/null || { rc=$?; say "dump opp rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/t2dump_opp/dump_meta.json ] || { say "dump opp paused"; exit 0; }
  say "dump opp done"
fi

# 6. Embed own + opp for all three models
for cfg in "seqoid_g_ft --no_val" "seqoid_g_scr --no_val" "seqoid_f_ft "; do
  set -- $cfg
  run=$1; shift
  if [ ! -f runs/$run/pred_trall_opp_7.npz ]; then
    say "embed $run start"
    $PY seqoid.py embed --data task2_seq.npz --players task2_player.npy \
      --dump_own runs/t2dump_own --dump_opp runs/t2dump_opp "$@" --out runs/$run >> $L 2>&1 < /dev/null || { rc=$?; say "embed $run rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
    say "embed $run done"
  fi
done

say "ALL_DONE"
