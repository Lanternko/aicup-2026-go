#!/usr/bin/env bash
set -euo pipefail
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python

# Phase 1: Zero-shot embed 8-layer SubCenter-3 44k-Fox checkpoints (step-0 ho_top1 = 0.3933!)
for s in 0 1 2; do
  OUT="runs/seqoid_zs_sub3_8L_s${s}"
  INIT="runs/seqagg_v2_sub3_8L_s${s}_fullft/best.pt"
  echo "=== [$(date +%H:%M:%S)] ZERO-SHOT ${OUT} from ${INIT} ==="
  $PY -u seqoid.py train \
    --data task2_seq.npz --players task2_player.npy \
    --dump runs/t2dump_own --no_val \
    --init "$INIT" --layers 8 --d 384 --att_heads 4 --geo --no_tok \
    --epochs 0 --seed "$((200 + s))" --out "$OUT"
  $PY -u seqoid.py embed \
    --data task2_seq.npz --players task2_player.npy \
    --dump_own runs/t2dump_own --dump_opp runs/t2dump_opp \
    --no_val --out "$OUT"
done

# Phase 2: Gentle fine-tune (lr=3e-5, w_lr=3e-4, margin=0.30, epochs=6) to push 0.3933 -> 0.41+
for s in 0 1 2; do
  OUT="runs/seqoid_ft_sub3_8L_s${s}"
  INIT="runs/seqagg_v2_sub3_8L_s${s}_fullft/best.pt"
  echo "=== [$(date +%H:%M:%S)] GENTLE-FT ${OUT} from ${INIT} ==="
  $PY -u seqoid.py train \
    --data task2_seq.npz --players task2_player.npy \
    --dump runs/t2dump_own --no_val \
    --init "$INIT" --layers 8 --d 384 --att_heads 4 --geo --no_tok \
    --margin 0.30 --epochs 6 --bs 512 --lr 3e-5 --w_lr 3e-4 \
    --keep_min 16 --seed "$((300 + s))" --out "$OUT"
  $PY -u seqoid.py embed \
    --data task2_seq.npz --players task2_player.npy \
    --dump_own runs/t2dump_own --dump_opp runs/t2dump_opp \
    --no_val --out "$OUT"
done
echo "=== [$(date +%H:%M:%S)] ALL_SUB3_8L_V2_DONE ==="
