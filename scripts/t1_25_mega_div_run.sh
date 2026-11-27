#!/bin/bash
set -e
cd ~/side_projects/aicup-go-t1eval
PY=~/venvs/aicup-t1/bin/python
export OMP_NUM_THREADS=4
LOG=logs/t1_25_mega_div.log
> $LOG

T=runs/v3bdev/emb.npz,runs/v3bdev_s1/emb.npz,runs/v3bdev_own/emb.npz
F=runs/v3bf/emb.npz,runs/v3bf_s1/emb.npz,runs/v3bf_own/emb.npz

echo "=== [$(date +%H:%M:%S)] 1. t1_25a: tf4_gru2_full + emb3 fp_v2_avg3_fullft (BiGRU+TF + Dual Backbone!) ===" >> $LOG
$PY -m task1.verify2 predict2 --out t1_25a_gru_fp \
    --emb_train $T --emb $F \
    --emb2 runs/seqagg_tf4_gru2_full/emb.npz \
    --emb3 runs/seqagg_fp_v2_avg3_fullft/emb.npz \
    --kg --rel --n_avg 10 --jos --o2o_tau 0.5 --o2o_min_games 2 >> $LOG 2>&1

echo "=== [$(date +%H:%M:%S)] 2. t1_25b: dual3_mega7_full_w35 + emb3 seqagg_gru_avg2ft (Pure BiGRU separate block!) ===" >> $LOG
$PY -m task1.verify2 predict2 --out t1_25b_dual_gru \
    --emb_train $T --emb $F \
    --emb2 runs/seqagg_dual3_mega7_full_w35/emb.npz \
    --emb3 runs/seqagg_gru_avg2ft/emb.npz \
    --kg --rel --n_avg 10 --jos --o2o_tau 0.5 --o2o_min_games 2 >> $LOG 2>&1

echo "=== [$(date +%H:%M:%S)] 3. t1_25c: v2_all6_fullft + emb3 fp_v2_avg3_fullft ===" >> $LOG
$PY -m task1.verify2 predict2 --out t1_25c_all6_fp \
    --emb_train $T --emb $F \
    --emb2 runs/seqagg_v2_all6_fullft/emb.npz \
    --emb3 runs/seqagg_fp_v2_avg3_fullft/emb.npz \
    --kg --rel --n_avg 10 --jos --o2o_tau 0.5 --o2o_min_games 2 >> $LOG 2>&1

echo "=== [$(date +%H:%M:%S)] 4. t1_25d: dual3_mega7_full_w35 + emb3 v2_sub3_avg3ft (8L SubCenter-3 separate block!) ===" >> $LOG
$PY -m task1.verify2 predict2 --out t1_25d_dual_sub3 \
    --emb_train $T --emb $F \
    --emb2 runs/seqagg_dual3_mega7_full_w35/emb.npz \
    --emb3 runs/seqagg_v2_sub3_avg3ft/emb.npz \
    --kg --rel --n_avg 10 --jos --o2o_tau 0.5 --o2o_min_games 2 >> $LOG 2>&1

echo "=== [$(date +%H:%M:%S)] ALL_T1_25_DONE ===" >> $LOG
