#!/bin/bash
# E-123 野狐小試驗：kfl 原配方（K=32、3 epoch、從 humanv0 起訓）＋野狐棋譜（task2/foxdata.py，每個野狐段位一個
#   專用頭 --fox_heads 7，比賽的 20 個頭只用比賽資料訓練），折 0（排除 fold1_rows，同 kfl0）。
# 閘門：epoch 1 結束的 eval 對照 kflB0 同位置（own nll 1.433／score 0.4986，opp 1.4306／0.546），由 session 判斷要不要砍。
# bash kfox_chain.sh <折> train|score。train 可接續（resume.pt，送 --pause checkpoint）；score 不能中途接續，
#   過了閘門才另外送（--pause stop），輸出在就跳過。
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2  # gq --workers 2
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
cd ~/side_projects/aicup-go-task2
PY=${PY:-~/venvs/gtzan/bin/python}
D=task2_seq_fox.npz
k=${1:-0}
stage=${2:-train}
ex=$([ $k = 0 ] && echo fold1_rows.npy || echo fold0_rows.npy)
o=runs/kfox$k
if [ $stage = train ]; then
if [ ! -f runs/kfox_smoke/train_done.json ]; then
  rm -rf runs/kfox_smoke
  $PY kgft.py train --data $D --exclude $ex --out runs/kfox_smoke --epochs 1 --K 4 --max_train 3000 --max_steps 40 \
    --eval_games 40 --fox_heads 7 --no_compile > runs/kfox_smoke.log 2>&1 < /dev/null || exit 1
  $PY kgft.py score --data task2_seq.npz --exclude $ex --out runs/kfox_smoke --score_max 30 --no_compile \
    >> runs/kfox_smoke.log 2>&1 < /dev/null || exit 1
fi
# 發散保護（11-17 kfox0 在 epoch 1 chunk 7 發散後加）：上次存檔後 skip 超過 20 步（batch loss > 3 或非有限）
#   就不存檔、lr 減半、退回前一個存檔（resume_prev.pt，最新那個可能已經在變壞）、exit 3，這裡接著跑；
#   先用強迫觸發的小測試確認這條路會動。11-17 15:50 起兩折 lr 都減半（out/lr_scale.json 0.5）：
#   折 0 從 ep1 chunk5 的存檔接著跑，折 1 重新開始（第一次在 ep1 chunk4 發散，留在 runs/kfox1_div）。
if [ ! -f runs/kfox_guard/ok ]; then
  rm -rf runs/kfox_guard
  G="$PY kgft.py train --data $D --exclude $ex --out runs/kfox_guard --epochs 1 --K 4 --max_train 3000 --max_steps 40 \
    --eval_games 40 --fox_heads 7 --no_compile --skip_loss 0.5 --max_skip 2"
  $G > runs/kfox_guard.log 2>&1 < /dev/null; r1=$?
  $G >> runs/kfox_guard.log 2>&1 < /dev/null; r2=$?
  [ $r1 = 3 ] && [ $r2 = 3 ] && grep -q "lr scale 0.5" runs/kfox_guard.log && grep -q '"scale": 0.25' runs/kfox_guard/lr_scale.json \
    || { echo "guard test failed: $r1 $r2" >> ${o}_train.log; exit 1; }
  touch runs/kfox_guard/ok
fi
for t in 1 2 3 4; do
  $PY kgft.py train --data $D --exclude $ex --out $o --epochs 3 --K 32 --evals_per_epoch 2 --fox_heads 7 \
    --skip_loss 3 --max_skip 20 --ebs 256 >> ${o}_train.log 2>&1 < /dev/null; rc=$?
  [ $rc = 0 ] && exit 0
  [ $rc = 3 ] || exit 1
done
exit 1
fi
[ -f $o/moves_opp.npz ] || $PY kgft.py score --data task2_seq.npz --exclude $ex --out $o --score_k 0 \
  > ${o}_score.log 2>&1 < /dev/null || exit 1
for s in own opp; do
  [ -f $o/feat_$s.npz ] || $PY polfeat.py dump $o/moves_$s.npz $o/feat_$s.npz >> ${o}_score.log 2>&1 || exit 1
done
echo FOLD_DONE >> ${o}_score.log
