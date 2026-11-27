#!/bin/bash
# E-124 折 0 評分（訓練跑完才做）：kgft score → polfeat dump own/opp。不可中途接續 → gq --pause stop。
cd ~/side_projects/aicup-go-task2
[ -f runs/kfox0/train_done.json ] || { echo "train not done" >> runs/kfox0_score.log; exit 1; }
exec bash kfox_chain.sh 0 score
