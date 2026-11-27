#!/bin/bash
# E-136 GPU 部分：競賽一 seqagg 加野狐帳號類別（GPL-3.0，報告要揭露）。
# seq = task1v2_seq_fox6k5.npz（比賽 977,779 列 + 野狐 group 7 前 6,500 類 x 100 盤）。
# runs/kgid1fox 已由 foxacct.py prefill 從 runs/kgid1 複製 chunk 0..487；這裡 dump 剩下 326 個 chunk（約 2.5h），
# 再跑 seqagg notok + --fox（6,500 類＝類別約翻倍）和 --fox_classes 3250（斜率），對照 seqagg_notok H1 0.7321。
# 全程可斷點續跑（dump 和 seqagg 都是 SIGTERM 存檔、同指令重跑接續）。
export CC=$HOME/.local/bin/zigcc
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
R=experiments/seqagg/runtime/fox
mkdir -p $R
echo $$ > $R/PIDS
SEQ=../aicup-go-task1/task1v2_seq_fox6k5.npz
B="--seq $SEQ --exclude ../aicup-go-task1/excl_H1_rows.npy --h1 H1_folds.npz --dump runs/kgid1fox --epochs 10 --save_last --no_tok --seed 0"
echo "$(date -Iseconds) start E-136 (smoke, dump 326 chunks ~2.5h, 2 seqagg runs ~30 min)" >> $R/orchestrate.log

# VRAM 取樣（gq 宣告用）：本腳本子程序的最大用量
( while sleep 20; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits >> $R/vram_samples.log 2>/dev/null; done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

if [ ! -e $R/SMOKE_OK ]; then  # seqagg 的野狐標籤路徑（dump 還沒完成的列是 0，只驗流程）
  rm -rf runs/seqagg_foxsmoke
  $PY seqagg.py train $B --out runs/seqagg_foxsmoke --fox --max_steps 30 > $R/smoke.log 2>&1 < /dev/null \
    && grep -q "fox: 6500 classes, 650000 games" $R/smoke.log && grep -q "rerun to continue" $R/smoke.log \
    || { echo "$(date -Iseconds) smoke failed" >> $R/orchestrate.log; touch $R/FAILED; exit 1; }
  rm -rf runs/seqagg_foxsmoke; touch $R/SMOKE_OK
  echo "$(date -Iseconds) smoke ok: $(grep 'train rows' $R/smoke.log)" >> $R/orchestrate.log
fi

L=runs/kgid1fox_dump.log
if [ ! -e runs/kgid1fox/dump_meta.json ]; then
  $PY kgid.py dump --seq $SEQ --h1 H1_folds.npz --out runs/kgid1fox --freeze 8 >> $L 2>&1 < /dev/null
  rc=$?
  if grep -q "dump complete" $L; then
    echo "$(date -Iseconds) dump done: $(grep 'H1 emb-only from dump' $L | tail -1)" >> $R/orchestrate.log
  elif tail -2 $L | grep -q "rerun the same command"; then
    echo "$(date -Iseconds) dump paused (SIGTERM), resumable" >> $R/orchestrate.log; exit 0
  else echo "$(date -Iseconds) dump exited rc=$rc without completing" >> $R/orchestrate.log; touch $R/FAILED; exit 1; fi
fi
# 預填的比賽列要和 kgid1 一致：H1 自檢必須是 0.6684
grep 'H1 emb-only from dump' $L | tail -1 | grep -q "'score': 0.6684" \
  || { echo "$(date -Iseconds) H1 dump check != 0.6684, stop" >> $R/orchestrate.log; touch $R/FAILED; exit 1; }

run() {  # name, extra args
  n=$1; shift
  L=runs/seqagg_$n.log
  [ -e runs/seqagg_$n/best.pt ] && grep -q "best H1" $L 2>/dev/null && return 0
  $PY seqagg.py train $B --out runs/seqagg_$n "$@" >> $L 2>&1 < /dev/null || { echo "$(date -Iseconds) $n train failed" >> $R/orchestrate.log; touch $R/FAILED; exit 1; }
  if tail -1 $L | grep -q "rerun to continue"; then echo "$(date -Iseconds) paused at $n (SIGTERM), resumable" >> $R/orchestrate.log; exit 0; fi
  echo "$(date -Iseconds) $n done: $(grep 'best H1' $L | tail -1)" >> $R/orchestrate.log
}
run fox6k5 --fox
run fox3k --fox --fox_classes 3250
rm -f $R/FAILED; touch $R/DONE
echo "$(date -Iseconds) done (max VRAM MiB: $(cut -d, -f2 $R/vram_samples.log | sort -n | tail -1))" >> $R/orchestrate.log
