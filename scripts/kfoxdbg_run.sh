#!/bin/bash
# E-124 續跑發散診斷（一次性）：複製折 0 的健康 resume.pt（11-17 14:30，ep1 chunk5，skip 0），
#   印續跑後每步 loss：compile＋更新、compile 凍結、no_compile＋更新。不寫回 runs/kfox0。
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/kfoxdbg.log
for m in upd frozen nocomp; do
  rm -rf runs/kfoxdbg_$m; mkdir -p runs/kfoxdbg_$m; cp runs/kfox0/resume.pt runs/kfoxdbg_$m/
  x=""; [ $m = frozen ] && x="--debug_frozen"; [ $m = nocomp ] && x="--no_compile"
  echo "=== $m" >> $L
  $PY kgft.py train --data task2_seq_fox.npz --exclude fold1_rows.npy --out runs/kfoxdbg_$m --epochs 3 --K 32 \
    --evals_per_epoch 2 --fox_heads 7 --skip_loss 3 --ebs 256 --debug_steps 300 $x 2>&1 < /dev/null | grep -v -i warn >> $L
  rm -f runs/kfoxdbg_$m/resume.pt
done
echo DBG_DONE >> $L
