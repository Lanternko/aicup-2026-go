#!/bin/bash
# kfc 評分（Fable 方案）：一次一折 bash kfcs_chain.sh <0|1> [等待的 pid]
#   A. 訓練玩家 50%（fold*_half_rows.npy）+ val + test，每盤分層 96 手（本方/對手 × 0-40/40-100/100+，每格 16）→ feat_*_s96.npz
#   B. 只有 val + test，全盤評分 → feat_*_full.npz
# 給了 pid 就先等那個程序（kfc_chain 的訓練）結束；如果它通過門檻、開始跑 48 手評分，就把它停掉。
k=${1:?fold 0|1}
wait_pid=$2
export PYTORCH_ALLOC_CONF=expandable_segments:True
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
cd ~/side_projects/aicup-go-task2
PY=${PY:-~/venvs/gtzan/bin/python}
ex=$([ $k = 0 ] && echo fold1_rows.npy || echo fold0_rows.npy)
sub=${ex/_rows/_half_rows}
o=runs/kfc$k
L=${o}_s96.log
if [ -n "$wait_pid" ]; then
  while kill -0 $wait_pid 2>/dev/null; do
    if grep -q GATE_PASS ${o}_train.log 2>/dev/null; then pkill -P $wait_pid; kill $wait_pid; fi
    sleep 60
  done
fi
[ -f $o/best.pt ] || { echo "no $o/best.pt" > $L; exit 1; }
$PY kgft.py score --data task2_seq.npz --exclude $ex --out $o --cond --score_subset $sub --score_strat 16 --score_tag _s96 \
    > $L 2>&1 < /dev/null || exit 1
for s in own opp; do $PY polfeat.py dump $o/moves_${s}_s96.npz $o/feat_${s}_s96.npz >> $L 2>&1 || exit 1; done
echo S96_DONE >> $L
$PY kgft.py score --data task2_seq.npz --exclude $ex --out $o --cond --score_eval_only --score_tag _full \
    >> $L 2>&1 < /dev/null || exit 1
for s in own opp; do $PY polfeat.py dump $o/moves_${s}_full.npz $o/feat_${s}_full.npz >> $L 2>&1 || exit 1; done
echo ALL_DONE >> $L
