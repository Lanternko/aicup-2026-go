#!/bin/bash
# E-139 競賽二對手辨識：把訓練玩家當類別的認人模型（kgid1 起步、CosFace），再輸出對手側的棋局嵌入。
#   bash oppid_chain.sh g   閘門版：類別只有非驗證玩家（--no_val），驗證題才量得到真實增益
#   bash oppid_chain.sh f   定稿版：全部訓練玩家都是類別（測試檔用）
# 流程：smoke（暫停→接續→predict）→ train 3 epoch（每 epoch 約 70～90 分）→ predict（約 50 分）。
# 可斷點續跑：train 收到 SIGTERM 存檔退出、同指令重跑接續；predict 以 row set 為單位跳過已寫好的檔。
t=${1:?g|f}
export PYTORCH_ALLOC_CONF=expandable_segments:True
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
o=runs/oppid_$t
R=experiments/oppid/runtime/$t
mkdir -p $R runs
echo $$ > $R/PIDS
say() { echo "$(date -Iseconds) $*" >> $R/orchestrate.log; }
[ -e runs/kgid1/best.pt ] || { say "runs/kgid1/best.pt missing"; touch $R/FAILED; exit 1; }
NV=$([ $t = g ] && echo --no_val)
B="--data task2_seq.npz --players task2_player.npy $NV"
say "start oppid_$t on $(hostname)"

if [ ! -e $R/SMOKE_OK ]; then
  s=runs/oppid_smoke_$t
  rm -rf $s
  S="$B --out $s --init runs/kgid1/best.pt --max_train 4000 --max_steps 60 --no_compile"
  $PY oppid.py train $S --stop_after 30 > $R/smoke.log 2>&1 < /dev/null \
    && grep -q "rerun the same command" $R/smoke.log \
    && $PY oppid.py train $S >> $R/smoke.log 2>&1 < /dev/null \
    && grep -q "resumed from" $R/smoke.log && grep -q "train complete" $R/smoke.log \
    && $PY oppid.py predict $B --out $s --pred_max 300 --no_compile >> $R/smoke.log 2>&1 < /dev/null \
    && grep -q "predict complete" $R/smoke.log \
    || { say "smoke failed (see $R/smoke.log)"; touch $R/FAILED; exit 1; }
  rm -rf $s; touch $R/SMOKE_OK
  say "smoke ok: $(grep 'train games' $R/smoke.log | head -1)"
fi

L=runs/oppid_${t}_train.log
if [ ! -e $o/train_done.json ]; then
  $PY oppid.py train $B --out $o --init runs/kgid1/best.pt --epochs 3 >> $L 2>&1 < /dev/null
  rc=$?
  if tail -2 $L | grep -q "rerun the same command"; then say "train paused (SIGTERM), resumable"; exit 0; fi
  [ -e $o/train_done.json ] || { say "train exited rc=$rc without completing"; touch $R/FAILED; exit 1; }
  say "train done: $(cat $o/train_done.json)"
fi

P=runs/oppid_${t}_pred.log
$PY oppid.py predict $B --out $o >> $P 2>&1 < /dev/null
rc=$?
if grep -q "predict complete" $P; then say "predict done: $(grep closed-set $P | tail -1)"; touch $R/DONE
elif [ $rc = 143 ]; then say "predict paused (SIGTERM), resumable"; exit 0
else say "predict exited rc=$rc"; touch $R/FAILED; exit 1; fi
