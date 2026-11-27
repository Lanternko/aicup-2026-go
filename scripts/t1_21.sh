#!/bin/bash
cd ~/side_projects/aicup-go-t1eval
export OMP_NUM_THREADS=4
T=runs/v3bdev/emb.npz,runs/v3bdev_s1/emb.npz,runs/v3bdev_own/emb.npz
F=runs/v3bf/emb.npz,runs/v3bf_s1/emb.npz,runs/v3bf_own/emb.npz
~/venvs/aicup-t1/bin/python -m task1.verify2 predict2 --out t1_21_v2all4f_p2o2o --emb_train $T --emb $F --emb2 runs/seqagg_v2_all4_fullft/emb.npz --kg --rel --n_avg 10 --jos --o2o_tau 0.5 --o2o_min_games 2 > logs/t1_21.log 2>&1
rc=$?; echo "rc=$rc" >> logs/t1_21.log; exit $rc
