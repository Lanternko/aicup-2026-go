#!/bin/bash
# E-144：競賽一野狐帳號類別從 13,000 加到全部 >=50 盤的 44,371 個（新增 31,371 個、2,329,352 列，每人 50～100 盤）。
# 對照 fox13k 單一 seed（candloo 不含 jos）0.7889／0.6906／0.6665／0.6763；
#      fox13kavg3＋jos 0.7965／0.6974／0.6776／0.6820（t1eval runs/joseki/cl_fox13kavg3_jos.npz，逐題配對）。
# 步驟：merge（接在 task1v2_seq_fox 後）→ prefill（沿用 kgid1fox13k 的 dump）→ dump 新增列（約 9.3h、dump_z 約 226GB）
#       → seqagg --fox seed 0／1／2 → 平均 → candloo。全程可斷點續跑（SIGTERM 存檔、同指令重跑接續；做完的步驟跳過）。
# 野狐資料 featurecat/go-dataset，GPL-3.0，報告要揭露。
export CC=$HOME/.local/bin/zigcc
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
EV=~/side_projects/aicup-go-t1eval
R=experiments/seqagg/runtime/fox44k
mkdir -p $R
echo $$ > $R/PIDS
log() { echo "$(date -Iseconds) $*" >> $R/orchestrate.log; }
fail() { log "$*"; touch $R/FAILED; exit 1; }
log "start E-144"

T1=../aicup-go-task1
S13=$T1/task1v2_seq_fox.npz
S=$T1/task1v2_seq_fox44k.npz
D=runs/kgid1fox44k
L=runs/kgid1fox44k_dump.log

if [ ! -e $S ]; then
  $PY foxacct/foxacct.py merge --seq $S13 --fox foxacct/fox_t1rows_b50_z.npz --out $S >> $L 2>&1 < /dev/null || fail "merge failed"
  $PY - $S13 $S >> $L 2>&1 <<'EOF' || { rm -f $S; fail "merged seq check failed"; }
import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
n = len(a["moves"])
for k in ("moves", "own", "group", "label", "player", "hd"):
    assert np.array_equal(a[k], b[k][:n]), k
new = b["label"][n:]
assert (b["group"][n:] == 7).all() and new.min() == int(a["n_classes"]) and int(b["n_classes"]) == new.max() + 1
print("merged seq ok:", len(b["moves"]), "rows, n_classes", int(b["n_classes"]), "new classes", len(np.unique(new)))
EOF
  log "merge done: $(tail -1 $L | cut -c1-150)"
fi
if [ ! -e $D/dump_done.npy ]; then
  rm -rf $D  # 預填中途被打斷的殘檔
  $PY foxacct/foxacct.py prefill --seq $S --src runs/kgid1fox13k --dst $D >> $L 2>&1 < /dev/null || fail "prefill failed"
  log "prefill done: $(tail -1 $L | cut -c1-120)"
fi
if [ ! -e $D/dump_meta.json ]; then
  $PY kgid.py dump --seq $S --h1 H1_folds.npz --out $D --freeze 8 >> $L 2>&1 < /dev/null
  rc=$?
  if grep -q "dump complete" $L; then log "dump done: $(grep 'H1 emb-only from dump' $L | tail -1)"
  elif tail -2 $L | grep -q "rerun the same command"; then log "dump paused (SIGTERM), resumable"; exit 0
  else fail "dump exited rc=$rc without completing"; fi
fi
grep 'H1 emb-only from dump' $L | tail -1 | grep -q "'score': 0.6684" || fail "H1 dump check != 0.6684, stop"

B="--seq $S --exclude $T1/excl_H1_rows.npy --h1 H1_folds.npz --dump $D --epochs 10 --save_last --no_tok --fox"
run() {
  n=$1; shift; LL=runs/seqagg_$n.log
  if ! { [ -e runs/seqagg_$n/best.pt ] && grep -q "best H1" $LL 2>/dev/null; }; then
    $PY seqagg.py train $B --out runs/seqagg_$n "$@" >> $LL 2>&1 < /dev/null || fail "$n train failed"
    if tail -1 $LL | grep -q "rerun to continue"; then log "paused at $n (SIGTERM), resumable"; exit 0; fi
    log "$n train done: $(grep "best H1" $LL | tail -1)"
  fi
  if [ ! -e runs/seqagg_$n/emb.npz ]; then
    $PY seqagg.py embed $B --out runs/seqagg_$n "$@" >> $LL 2>&1 < /dev/null || fail "$n embed failed"
  fi
}
avg() {  # out, members...
  o=$1; shift
  [ -e runs/seqagg_$o/emb.npz ] && return 0
  mkdir -p runs/seqagg_$o
  $PY - $o "$@" >> $R/orchestrate.log 2>&1 <<"EOF" || fail "$o avg failed"
import sys, os, numpy as np
o, names = sys.argv[1], sys.argv[2:]
zs = [np.load(f"runs/seqagg_{n}/emb.npz") for n in names]
rows = zs[0]["rows"]
assert all(np.array_equal(z["rows"], rows) for z in zs)
E = 0
for z in zs:
    e = z["emb"].astype(np.float32)
    E = E + e / np.linalg.norm(e, axis=1, keepdims=True)
np.savez_compressed(f"runs/seqagg_{o}/emb.tmp.npz", rows=rows, emb=(E / len(zs)).astype(np.float16), epoch=10)
os.replace(f"runs/seqagg_{o}/emb.tmp.npz", f"runs/seqagg_{o}/emb.npz")
print(o, "written from", names)
EOF
}
cand() {  # name, extra candloo args（CPU）
  n=$1; shift; C=$EV/runs/candloo_e144_$n.log
  [ -e $C ] && grep -q "^done" $C && return 0
  mkdir -p $EV/runs/seqagg_$n && cp runs/seqagg_$n/emb.npz $EV/runs/seqagg_$n/emb.npz || fail "$n copy failed"
  ( cd $EV && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ~/venvs/aicup-t1/bin/python -m task1.candloo \
      --kgid runs/seqagg_$n/emb.npz --emb2 --w 0.25 "$@" > $C 2>&1 < /dev/null ) || fail "$n candloo failed"
  log "$n candloo: $(grep -A1 -E "^== " $C | grep -vE "^--" | tr -s " " | tr "\n" " " | cut -c1-600)"
}
pair() {  # name：和 fox13kavg3＋jos 逐題配對
  ( cd $EV && ~/venvs/aicup-t1/bin/python - $1 <<"EOF"
import sys, numpy as np
a, b = np.load("runs/joseki/cl_fox13kavg3_jos.npz"), np.load(f"runs/joseki/cl_{sys.argv[1]}_jos.npz")
out = []
for k in a.files:
    d = b[k] - a[k]
    out.append(f"{k} {d.mean():+.4f}+-{d.std() / np.sqrt(len(d)):.4f}")
d = np.concatenate([b[k] - a[k] for k in a.files if k != "H1"])
print(sys.argv[1], "vs fox13kavg3+jos:", " ".join(out), f"| 3-pool {d.mean():+.4f}+-{d.std() / np.sqrt(len(d)):.4f}")
EOF
  ) >> $R/orchestrate.log 2>&1 || fail "$1 pair failed"
}

run fox44k --seed 0
cand fox44k
run fox44k_s1 --seed 1
run fox44k_s2 --seed 2
avg fox44kavg3 fox44k fox44k_s1 fox44k_s2
cand fox44kavg3 --jos --save runs/joseki/cl_fox44kavg3_jos.npz
pair fox44kavg3
avg foxavg6b fox13k fox13k_s1 fox13k_s2 fox44k fox44k_s1 fox44k_s2
cand foxavg6b --jos --save runs/joseki/cl_foxavg6b_jos.npz
pair foxavg6b

rm -f $R/FAILED; touch $R/DONE
log "done"
