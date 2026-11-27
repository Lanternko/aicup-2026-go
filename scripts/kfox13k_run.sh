#!/bin/bash
# E-138：競賽一野狐帳號類別的後續（E-136 fox6k5 H1 0.7422 對 notok 0.7321）。野狐資料 GPL-3.0，報告要揭露。
# A. fox6k5 補 emb.npz，加訓 notok seed 1、2，三個正規化後平均（foxavg3）；各跑 candloo --emb2（對照 avg4：
#    H1 0.7676／H1-7 0.6585／pub 0.6517／priv 0.6576）。
# B. 全部 13,000 類：runs/kgid1fox 預填到 runs/kgid1fox13k，dump 剩下約 65 萬列（約 2.6h、dump_z 約 112GB），
#    seqagg --fox（seed 0），embed，candloo。
# 全程可斷點續跑（dump 和 seqagg 都是 SIGTERM 存檔、同指令重跑接續；每步做完就跳過）。
export CC=$HOME/.local/bin/zigcc
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
EV=~/side_projects/aicup-go-t1eval
R=experiments/seqagg/runtime/fox13k
mkdir -p $R
echo $$ > $R/PIDS
log() { echo "$(date -Iseconds) $*" >> $R/orchestrate.log; }
fail() { log "$*"; touch $R/FAILED; exit 1; }
log "start E-138 (A: 2 seeds + candloo ~40 min; B: prefill + dump ~2.6h + seqagg + candloo)"

( while sleep 20; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits >> $R/vram_samples.log 2>/dev/null; done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

T1=../aicup-go-task1
run() {  # name, seq, dump, extra args：train（可續跑）＋ embed
  n=$1; seq=$2; dump=$3; shift 3
  B="--seq $seq --exclude $T1/excl_H1_rows.npy --h1 H1_folds.npz --dump $dump --epochs 10 --save_last --no_tok"
  L=runs/seqagg_$n.log
  if ! { [ -e runs/seqagg_$n/best.pt ] && grep -q "best H1" $L 2>/dev/null; }; then
    $PY seqagg.py train $B --out runs/seqagg_$n "$@" >> $L 2>&1 < /dev/null || fail "$n train failed"
    if tail -1 $L | grep -q "rerun to continue"; then log "paused at $n (SIGTERM), resumable"; exit 0; fi
    log "$n train done: $(grep 'best H1' $L | tail -1)"
  fi
  if [ ! -e runs/seqagg_$n/emb.npz ]; then
    $PY seqagg.py embed $B --out runs/seqagg_$n "$@" >> $L 2>&1 < /dev/null || fail "$n embed failed"
    log "$n embed done: $(grep 'H1 emb-only' $L | tail -1 | cut -c1-110)"
  fi
}
cand() {  # name：emb.npz 複製到 t1eval，跑 candloo --emb2（CPU）
  n=$1
  [ -e $EV/runs/candloo_e138_$n.log ] && grep -q "^done" $EV/runs/candloo_e138_$n.log && return 0
  mkdir -p $EV/runs/seqagg_$n && cp runs/seqagg_$n/emb.npz $EV/runs/seqagg_$n/emb.npz || fail "$n copy failed"
  ( cd $EV && OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 ~/venvs/aicup-t1/bin/python -m task1.candloo \
      --kgid runs/seqagg_$n/emb.npz --emb2 --w 0.25 > runs/candloo_e138_$n.log 2>&1 < /dev/null ) || fail "$n candloo failed"
  log "$n candloo: $(grep -A1 -E '^== ' $EV/runs/candloo_e138_$n.log | grep -vE '^--' | tr -s ' ' | tr '\n' ' ' | cut -c1-600)"
}

# ---- A：6,500 類
S6=$T1/task1v2_seq_fox6k5.npz
run fox6k5 $S6 runs/kgid1fox --fox --seed 0
cand fox6k5
run fox6k5_s1 $S6 runs/kgid1fox --fox --seed 1
run fox6k5_s2 $S6 runs/kgid1fox --fox --seed 2
if [ ! -e runs/seqagg_foxavg3/emb.npz ]; then
  mkdir -p runs/seqagg_foxavg3
  $PY - >> $R/orchestrate.log 2>&1 <<'EOF' || fail "foxavg3 failed"
import numpy as np
zs = [np.load(f"runs/seqagg_{n}/emb.npz") for n in ("fox6k5", "fox6k5_s1", "fox6k5_s2")]
rows = zs[0]["rows"]
assert all(np.array_equal(z["rows"], rows) for z in zs)
E = 0
for z in zs:
    e = z["emb"].astype(np.float32)
    E = E + e / np.linalg.norm(e, axis=1, keepdims=True)
np.savez_compressed("runs/seqagg_foxavg3/emb.tmp.npz", rows=rows, emb=(E / len(zs)).astype(np.float16), epoch=10)
import os; os.replace("runs/seqagg_foxavg3/emb.tmp.npz", "runs/seqagg_foxavg3/emb.npz")
print("foxavg3 written", E.shape)
EOF
fi
cand foxavg3

# ---- B：13,000 類
S13=$T1/task1v2_seq_fox.npz
D13=runs/kgid1fox13k
L=runs/kgid1fox13k_dump.log
if [ ! -e $D13/dump_done.npy ]; then
  rm -rf $D13  # 預填中途被打斷的殘檔
  $PY foxacct/foxacct.py prefill --seq $S13 --src runs/kgid1fox --dst $D13 >> $L 2>&1 < /dev/null || fail "prefill failed"
  log "prefill done: $(tail -1 $L | cut -c1-120)"
fi
if [ ! -e $D13/dump_meta.json ]; then
  $PY kgid.py dump --seq $S13 --h1 H1_folds.npz --out $D13 --freeze 8 >> $L 2>&1 < /dev/null
  rc=$?
  if grep -q "dump complete" $L; then log "dump done: $(grep 'H1 emb-only from dump' $L | tail -1)"
  elif tail -2 $L | grep -q "rerun the same command"; then log "dump paused (SIGTERM), resumable"; exit 0
  else fail "dump exited rc=$rc without completing"; fi
fi
grep 'H1 emb-only from dump' $L | tail -1 | grep -q "'score': 0.6684" || fail "H1 dump check != 0.6684, stop"
run fox13k $S13 $D13 --fox --seed 0
cand fox13k

rm -f $R/FAILED; touch $R/DONE
log "done (max VRAM MiB: $(cut -d, -f2 $R/vram_samples.log | sort -n | tail -1))"
