#!/bin/bash
# E-137 野狐全量（gpu5090，3.5 級填空；Fable 第十一次諮詢否決就砍）：kfox 原配方（K=32、3 epoch、--fox_heads 7、
#   lr 減半起跑同 kfox1）但每個 epoch 換一批不重複的野狐 28 萬盤（foxdata.py build --per_rank 120000 → 84 萬盤，
#   kgft --fox_per_epoch 280000）。比賽列與步數和 kfox 完全相同，只多了野狐多樣性（3 倍不同棋局）。
# bash kfb_chain.sh <折> train|score。train 可接續（--pause checkpoint）；score 不能中途接續（--pause stop），輸出在就跳過。
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2  # gq --workers 2
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
cd ~/side_projects/aicup-go-task2
PY=${PY:-~/venvs/gtzan/bin/python}
D=task2_seq_foxbig.npz
k=${1:-0}
stage=${2:-train}
ex=$([ $k = 0 ] && echo fold1_rows.npy || echo fold0_rows.npy)
o=runs/kfb$k
if [ $stage = train ]; then
# 兩折共用一份資料：用 flock 讓先到的那折建，另一折等
( flock 9
  [ -f $D ] || $PY -I foxdata.py build --seq task2_seq.npz --parts "$HOME/data/fox_parsed/fox_*.npz" --per_rank 120000 \
    --out $D >> runs/kfb_build.log 2>&1 < /dev/null
) 9> runs/kfb_build.lock
[ -f $D ] || { echo "build failed" >> ${o}_train.log; exit 1; }
if [ -f $o/train_done.json ]; then
  :  # 訓練已完成（評分階段被搶後重跑）
else
if [ ! -f runs/kfb_smoke_$k/train_done.json ]; then
  rm -rf runs/kfb_smoke_$k
  $PY kgft.py train --data $D --exclude $ex --out runs/kfb_smoke_$k --epochs 3 --K 4 --max_train 3000 --max_steps 20 \
    --eval_games 40 --fox_heads 7 --fox_per_epoch 300 --no_compile > runs/kfb_smoke_$k.log 2>&1 < /dev/null \
    || { echo "smoke failed" >> ${o}_train.log; exit 1; }
  grep -q "fox_per_epoch:" runs/kfb_smoke_$k.log || { echo "smoke: no fox_per_epoch line" >> ${o}_train.log; exit 1; }
fi
mkdir -p $o
[ -f $o/lr_scale.json ] || echo '{"scale": 0.5}' > $o/lr_scale.json
for t in 1 2 3 4; do
  $PY kgft.py train --data $D --exclude $ex --out $o --epochs 3 --K 32 --evals_per_epoch 2 --fox_heads 7 \
    --fox_per_epoch 280000 --skip_loss 3 --max_skip 20 --ebs 256 >> ${o}_train.log 2>&1 < /dev/null; rc=$?
  [ $rc = 0 ] && break
  [ $rc = 3 ] || exit 1
done
[ $rc = 0 ] || exit 1
fi
fi
# train 完直接接評分（同一個 gq 工作，評分階段不能中途接續，被搶就整段重評）
[ -f $o/moves_opp.npz ] || $PY kgft.py score --data task2_seq.npz --exclude $ex --out $o --score_k 0 \
  > ${o}_score.log 2>&1 < /dev/null || exit 1
for s in own opp; do
  [ -f $o/feat_$s.npz ] || $PY polfeat.py dump $o/moves_$s.npz $o/feat_$s.npz >> ${o}_score.log 2>&1 || exit 1
done
echo FOLD_DONE >> ${o}_score.log
