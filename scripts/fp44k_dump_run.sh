#!/bin/bash
set -e
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
T1=../aicup-go-task1
LOG=runs/fp44k_dump_orch.log
log() { echo "$(date -Iseconds) $*" | tee -a $LOG; }

log "start kgid_foxpol3 44k dump extension (fixed prefill -> symlink)"

BIG=/mnt/seagate/${USER}_kgid_foxpol44k
S13=$T1/task1v2_seq_fox.npz
S44=$T1/task1v2_seq_fox44k.npz
if [ ! -e $S44 ]; then
  $PY foxacct.py merge --seq $S13 --fox ~/data/fox_acct/fox_t1rows_b50.npz --out $S44 >> $LOG 2>&1
  log "merged $S44"
fi

if [ ! -e $BIG/dump_done.npy ]; then
  rm -rf $BIG runs/kgid_foxpol44k
  $PY foxacct.py prefill --seq $S44 --src runs/kgid_foxpol --dst $BIG >> $LOG 2>&1
  log "prefill done: $(tail -n 1 $LOG)"
fi
[ ! -e runs/kgid_foxpol44k ] && ln -s $BIG runs/kgid_foxpol44k
cp -n runs/kgid_foxpol/best.pt runs/kgid_foxpol44k/best.pt

DL=runs/kgid_foxpol44k_dump.log
if [ ! -e runs/kgid_foxpol44k/dump_meta.json ]; then
  $PY kgid.py dump --seq $S44 --h1 H1_folds.npz --out runs/kgid_foxpol44k --freeze 6 --pol_feat >> $DL 2>&1 < /dev/null
  if grep -q "dump complete" $DL; then
    log "dump44k done: $(grep 'H1 emb-only from dump' $DL | tail -n 1)"
  elif tail -n 2 $DL | grep -q "rerun the same command"; then
    log "paused at dump44k (SIGTERM)"; exit 0
  else
    log "dump44k exited unexpectedly"; exit 1
  fi
fi

log "ALL DONE"
