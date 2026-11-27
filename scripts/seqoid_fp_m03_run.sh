#!/bin/bash
# E-166 (gpu5090): 3x margin=0.30 fine-tuned 44k-Fox SeqAgg models on independent KataGo trunk `kgid_foxpol`
# (s0, s1, s2_fullft) -> 5-model kgid_foxpol cosine-averaged ensemble (zero dump time, 95%+ GPU util!)
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/seqoid_fp_m03.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

train_m() {
  local name=$1 init=$2
  [ -f runs/$name/train_done.json ] && return 0
  say "train $name start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump runs/t2dump_foxpol_own \
    --no_tok --d 384 --layers 6 --att_heads 4 --geo --bs 512 --margin 0.30 \
    --init $init --lr 3e-5 --w_lr 5e-4 --epochs 8 --out runs/$name >> $L 2>&1 < /dev/null \
    || { rc=$?; say "train $name rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/$name/train_done.json ] || { say "train $name paused"; exit 0; }
  say "train $name done"
}

train_m seqoid_fp_s0_m03 runs/seqagg_fp_v2_s0_fullft/best.pt
train_m seqoid_fp_s1_m03 runs/seqagg_fp_v2_s1_fullft/best.pt
train_m seqoid_fp_s2_m03 runs/seqagg_fp_v2_s2_fullft/best.pt

for run in seqoid_fp_s0_m03 seqoid_fp_s1_m03 seqoid_fp_s2_m03; do
  if [ ! -f runs/$run/pred_trall_opp_7.npz ]; then
    say "embed $run start"
    $PY seqoid.py embed --data task2_seq.npz --players task2_player.npy \
      --dump_own runs/t2dump_foxpol_own --dump_opp runs/t2dump_foxpol_opp \
      --sets ho,valq_opp,test_opp,trall_opp_0,trall_opp_1,trall_opp_2,trall_opp_3,trall_opp_4,trall_opp_5,trall_opp_6,trall_opp_7 \
      --out runs/$run >> $L 2>&1 < /dev/null || { rc=$?; say "embed $run rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
    say "embed $run done"
  fi
done

RUNS="runs/seqoid_fp_s0_m03,runs/seqoid_fp_s1_m03,runs/seqoid_fp_s2_m03,runs/seqoid_fp_v2,runs/seqoid_fp_v2b"
for kk in 100:1.0 75:0.75 50:0.5; do
  k=${kk%%:*}; kv=${kk##*:}
  [ -f setkfl/soid_fp5_v3_k$k.npz ] || {
    say "build soid_fp5_v3_k$k"
    $PY -u oppfeat_ens_v2.py --runs "$RUNS" --keep $kv --csls_alpha 0.30 --rematch_th 0.48 \
      --winlead setkfl/winlead_k8.npz --out setkfl/soid_fp5_v3_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_fp5_v3_tmp.npz setkfl/soid_fp5_v3_k$k.npz || { say "build fp5 k$k failed"; exit 1; }
  }
done

say "ALL_DONE"
