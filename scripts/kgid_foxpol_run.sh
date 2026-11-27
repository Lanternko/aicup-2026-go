#!/bin/bash
set -e
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
T1=../aicup-go-task1
LOG=runs/kgid_foxpol_orch.log
log() { echo "$(date -Iseconds) $*" | tee -a $LOG; }

log "start kgid_foxpol (18,946 classes = comp + fox13k, pol_feat + prev_mv, freeze=6)"

# 1. Symlink big output dir to /mnt/seagate (L-025)
BIG=/mnt/seagate/${USER}_kgid_foxpol
mkdir -p $BIG
[ ! -e runs/kgid_foxpol ] && ln -s $BIG runs/kgid_foxpol

# 2. Merge comp + fox13k seq npz locally on gpu5090
S=$T1/task1v2_seq_fox.npz
if [ ! -e $S ]; then
  $PY foxacct.py merge --seq $T1/task1v2_seq.npz --fox ~/data/fox_acct/fox_t1rows_a13k.npz --out $S >> $LOG 2>&1
  log "merged $S"
fi

# 3. Train kgid_foxpol (resumable via ckpt.pt; zero-init residual pol_head on kgid1 trunk+head)
TL=runs/kgid_foxpol_train.log
if ! { [ -e runs/kgid_foxpol/best.pt ] && grep -q "^done;" $TL 2>/dev/null; }; then
  $PY kgid.py train --seq $S --exclude $T1/excl_H1_rows.npy --h1 H1_folds.npz \
      --out runs/kgid_foxpol --init runs/kgid1/best.pt --fox --pol_feat \
      --freeze 6 --K 16 --games 32 --epochs 3 --lr 2e-5 --head_lr 3e-4 --w_lr 5e-3 --margin 0.05 \
      --eval_every 5000 --ckpt_min 10 >> $TL 2>&1 < /dev/null
  if tail -n 1 $TL | grep -q "rerun to continue"; then log "paused at train (SIGTERM)"; exit 0; fi
  log "train done: $(grep '^done;' $TL | tail -n 1)"
fi

# 4. Dump K=96 for all 2.28M rows (comp + fox13k, resumable)
DL=runs/kgid_foxpol_dump.log
if [ ! -e runs/kgid_foxpol/dump_meta.json ]; then
  $PY kgid.py dump --seq $S --h1 H1_folds.npz --out runs/kgid_foxpol --freeze 6 --pol_feat >> $DL 2>&1 < /dev/null
  if grep -q "dump complete" $DL; then
    log "dump done: $(grep 'H1 emb-only from dump' $DL | tail -n 1)"
  elif tail -n 2 $DL | grep -q "rerun the same command"; then
    log "paused at dump (SIGTERM)"; exit 0
  else
    log "dump exited unexpectedly"; exit 1
  fi
fi

# 5. Train seqagg v2 (d=384, 6L, 4H, geo) on kgid_foxpol dump (seed 0 + comp FT)
ARCH="--d 384 --layers 6 --att_heads 4 --geo --no_tok --save_last"
B13="--seq $S --exclude $T1/excl_H1_rows.npy --h1 H1_folds.npz --dump runs/kgid_foxpol --epochs 10 --fox $ARCH"
SL=runs/seqagg_fp_v2_s0.log
if ! { [ -e runs/seqagg_fp_v2_s0/best.pt ] && grep -q "best H1" $SL 2>/dev/null; }; then
  $PY seqagg.py train $B13 --seed 0 --out runs/seqagg_fp_v2_s0 >> $SL 2>&1 < /dev/null
  if tail -n 1 $SL | grep -q "rerun to continue"; then log "paused at seqagg (SIGTERM)"; exit 0; fi
  log "fp_v2_s0 train: $(grep 'best H1' $SL | tail -n 1)"
fi
if [ ! -e runs/seqagg_fp_v2_s0/emb.npz ]; then
  $PY seqagg.py embed $B13 --out runs/seqagg_fp_v2_s0 >> $SL 2>&1 < /dev/null
  log "fp_v2_s0 embed: $(grep 'H1 emb-only' $SL | tail -n 1)"
fi

# 6. Comp-only fine-tune (dev + full with H1)
for mode in dev full; do
  if [ "$mode" = "dev" ]; then
    dst="fp_v2_s0ft"; ex="--exclude $T1/excl_H1_rows.npy"
  else
    dst="fp_v2_s0_fullft"; ex=""
  fi
  BC="--seq $S $ex --h1 H1_folds.npz --dump runs/kgid_foxpol --epochs 3 $ARCH"
  LF=runs/seqagg_${dst}.log
  if ! { [ -e runs/seqagg_${dst}/best.pt ] && grep -q "best H1" $LF 2>/dev/null; }; then
    $PY seqagg.py train $BC --init runs/seqagg_fp_v2_s0/best.pt --lr 3e-5 --w_lr 3e-4 --seed 0 --out runs/seqagg_${dst} >> $LF 2>&1 < /dev/null
    if tail -n 1 $LF | grep -q "rerun to continue"; then log "paused at $dst (SIGTERM)"; exit 0; fi
    log "$dst train: $(grep 'best H1' $LF | tail -n 1)"
  fi
  if [ ! -e runs/seqagg_${dst}/emb.npz ]; then
    $PY seqagg.py embed $BC --out runs/seqagg_${dst} >> $LF 2>&1 < /dev/null
    log "$dst embed: $(grep 'H1 emb-only' $LF | tail -n 1)"
  fi
done

log "ALL DONE"
