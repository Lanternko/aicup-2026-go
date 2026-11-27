#!/bin/bash
set -e
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
T1=../aicup-go-task1
S=$T1/task1v2_seq_fox.npz
SRC=/mnt/seagate/${USER}_kgid_foxpol
NVME=/tmp/${USER}_fp_nvme
LOG=runs/fp_v2_nvme_orch.log
log() { echo "$(date -Iseconds) $*" | tee -a $LOG; }

cleanup() { rm -rf "$NVME"; log "cleaned $NVME"; }
trap cleanup EXIT

log "copying dump from HDD ($SRC) to NVMe ($NVME) for 50x faster seqagg..."
mkdir -p "$NVME"
cp -u "$SRC/dump_nv.npy" "$SRC/dump_turns.npy" "$SRC/dump_z.npy" "$NVME/"
log "copy done: $(du -sh $NVME)"

ARCH="--d 384 --layers 6 --att_heads 4 --geo --no_tok --save_last"

run_seed() {
  sd=$1
  tag="fp_v2_s${sd}"
  B13="--seq $S --exclude $T1/excl_H1_rows.npy --h1 H1_folds.npz --dump $NVME --epochs 10 --fox $ARCH"
  LL=runs/seqagg_${tag}.log
  rm -f runs/seqagg_${tag}/ckpt.pt  # clean any slow HDD partial ckpt for s0
  if ! { [ -e runs/seqagg_${tag}/best.pt ] && grep -q "best H1" $LL 2>/dev/null; }; then
    $PY seqagg.py train $B13 --seed $sd --out runs/seqagg_${tag} > $LL 2>&1 < /dev/null
    log "$tag train: $(grep 'best H1' $LL | tail -n 1)"
  fi
  if [ ! -e runs/seqagg_${tag}/emb.npz ]; then
    $PY seqagg.py embed $B13 --out runs/seqagg_${tag} >> $LL 2>&1 < /dev/null
    log "$tag embed: $(grep 'H1 emb-only' $LL | tail -n 1)"
  fi

  for mode in dev full; do
    if [ "$mode" = "dev" ]; then
      dst="${tag}ft"; ex="--exclude $T1/excl_H1_rows.npy"
    else
      dst="${tag}_fullft"; ex=""
    fi
    BC="--seq $S $ex --h1 H1_folds.npz --dump $NVME --epochs 3 $ARCH"
    LF=runs/seqagg_${dst}.log
    if ! { [ -e runs/seqagg_${dst}/best.pt ] && grep -q "best H1" $LF 2>/dev/null; }; then
      $PY seqagg.py train $BC --init runs/seqagg_${tag}/best.pt --lr 3e-5 --w_lr 3e-4 --seed $sd --out runs/seqagg_${dst} >> $LF 2>&1 < /dev/null
      log "$dst train: $(grep 'best H1' $LF | tail -n 1)"
    fi
    if [ ! -e runs/seqagg_${dst}/emb.npz ]; then
      $PY seqagg.py embed $BC --out runs/seqagg_${dst} >> $LF 2>&1 < /dev/null
      log "$dst embed: $(grep 'H1 emb-only' $LF | tail -n 1)"
    fi
  done
}

avg() {
  o=$1; shift
  mkdir -p runs/seqagg_$o
  $PY - $o "$@" >> $LOG 2>&1 <<"EOF"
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

run_seed 0
run_seed 1
run_seed 2

avg fp_v2_avg3ft fp_v2_s0ft fp_v2_s1ft fp_v2_s2ft
avg fp_v2_avg3_fullft fp_v2_s0_fullft fp_v2_s1_fullft fp_v2_s2_fullft

log "ALL DONE"
