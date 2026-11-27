#!/bin/bash
# kfl-B（Fable 第三次追問第 1 項）：kfl 原配方（K=32、3 epoch、從 humanv0 起訓、不 --init），換成和舊折正交的玩家折分
#   foldB0_rows = fold0_half ∪ fold1_half（舊兩折各一半玩家），foldB1_rows = 其餘訓練列
#   kflB0 訓練 B0、評 B1 + val + test；kflB1 反過來。評分全盤（--score_k 0），接著 polfeat dump。
# bash kflB_chain.sh [折...]   預設 0 1 依序
export PYTORCH_ALLOC_CONF=expandable_segments:True
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
cd ~/side_projects/aicup-go-task2
PY=${PY:-~/venvs/gtzan/bin/python}
for k in ${@:-0 1}; do
  ex=$([ $k = 0 ] && echo foldB1_rows.npy || echo foldB0_rows.npy)
  o=runs/kflB$k
  $PY kgft.py train --data task2_seq.npz --exclude $ex --out $o --epochs 3 --K 32 --evals_per_epoch 2 > ${o}_train.log 2>&1 < /dev/null || exit 1
  $PY kgft.py score --data task2_seq.npz --exclude $ex --out $o --score_k 0 > ${o}_score.log 2>&1 < /dev/null || exit 1
  for s in own opp; do $PY polfeat.py dump $o/moves_$s.npz $o/feat_$s.npz >> ${o}_score.log 2>&1 || exit 1; done
  echo FOLD_DONE >> ${o}_score.log
done
echo ALL_DONE >> runs/kflB_chain.log
