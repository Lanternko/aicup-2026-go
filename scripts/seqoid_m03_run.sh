#!/bin/bash
# E-153 (gpu5090-3): 4x margin=0.3 fine-tuned 44k-Fox SeqAgg v2/v2b models -> 6-model COSINE-AVERAGED
# embedding ensemble (oppfeat_ens.py + continuous sub-rank) -> 4 SplitNet groups! Zero dump time!
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/seqoid_m03.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

train_m() {
  local name=$1 init=$2 d=$3 ah=$4 bs=$5
  [ -f runs/$name/train_done.json ] && return 0
  say "train $name start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump runs/t2dump_own \
    --no_tok --d $d --layers 6 --att_heads $ah --geo --bs $bs --margin 0.30 \
    --init $init --lr 3e-5 --w_lr 5e-4 --epochs 8 --out runs/$name >> $L 2>&1 < /dev/null \
    || { rc=$?; say "train $name rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/$name/train_done.json ] || { say "train $name paused"; exit 0; }
  say "train $name done"
}

train_m seqoid_v2b_m03  runs/seqagg_v2b_44k_s0_fullft/best.pt 512 8 384
train_m seqoid_v2s1_m03 runs/seqagg_v2_44k_s1_fullft/best.pt  384 4 512
train_m seqoid_v2s2_m03 runs/seqagg_v2_44k_s2_fullft/best.pt  384 4 512
train_m seqoid_v2s3_m03 runs/seqagg_v2_44k_s3m03/best.pt      384 4 512

for run in seqoid_v2b_m03 seqoid_v2s1_m03 seqoid_v2s2_m03 seqoid_v2s3_m03; do
  if [ ! -f runs/$run/pred_trall_opp_7.npz ]; then
    say "embed $run start"
    $PY seqoid.py embed --data task2_seq.npz --players task2_player.npy \
      --dump_own runs/t2dump_own --dump_opp runs/t2dump_opp \
      --sets ho,valq_opp,test_opp,trall_opp_0,trall_opp_1,trall_opp_2,trall_opp_3,trall_opp_4,trall_opp_5,trall_opp_6,trall_opp_7 \
      --out runs/$run >> $L 2>&1 < /dev/null || { rc=$?; say "embed $run rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
    say "embed $run done"
  fi
done

RUNS="runs/seqoid_v2b_m03,runs/seqoid_v2s1_m03,runs/seqoid_v2s2_m03,runs/seqoid_v2s3_m03,runs/seqoid_v2b_f,runs/seqoid_v2_f"
for kk in 100:1.0 75:0.75 50:0.5; do k=${kk%%:*}; kv=${kk##*:}
  [ -e setkfl/soid_ens6_k$k.npz ] || {
    say "oppfeat_ens k$k start"
    $PY oppfeat_ens.py --runs "$RUNS" --keep $kv --out setkfl/soid_ens6_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_ens6_tmp.npz setkfl/soid_ens6_k$k.npz || { say "oppfeat_ens k$k failed"; exit 1; }
  }
done

cd setkfl
L=../runs/seqoid_m03.log
B="--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256"
run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/seqoid_m03/DONE_$tag ] && return 0
  mkdir -p runs/seqoid_m03/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/seqoid_m03/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s $B --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/seqoid_m03/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/seqoid_m03/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group ens6_attmix --oid soid_ens6_k100.npz,soid_ens6_k75.npz,soid_ens6_k50.npz --oid_eval soid_ens6_k75.npz,soid_ens6_k100.npz,soid_ens6_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group ens6_att100 --oid soid_ens6_k100.npz --oid_eval soid_ens6_k100.npz,soid_ens6_k75.npz,soid_ens6_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group ens6_att75  --oid soid_ens6_k75.npz  --oid_eval soid_ens6_k75.npz,soid_ens6_k100.npz,soid_ens6_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group ens6_mha4   --oid soid_ens6_k75.npz  --oid_eval soid_ens6_k75.npz,soid_ens6_k100.npz,soid_ens6_k50.npz --oid_stream opp --oid_pool mha4 || exit 1

say "ALL_DONE"
