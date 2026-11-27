#!/bin/bash
# E-156 (gpu5090): 4th KataGo b18 trunk -- brand-new runs/kgid_foxpol/best.pt (step 145k, Fox + Task 1)!
# Dumps K=96 own+opp on FAST NVMe (runs/t2dump_foxpol_{own,opp}, 96GB / 267GB free) -> trains SeqAgg v2 + v2b
# (ALL 7,903 classes, margin=0.30, geo, att4/8) -> oppfeat_ens -> 4 SplitNet groups!
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/seqoid_foxpol.log
mkdir -p runs
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

# 1. Dump own + opp K=96 on fast NVMe
if [ ! -f runs/t2dump_foxpol_own/dump_meta.json ]; then
  say "dump own start"
  $PY seqoid.py dump --data task2_seq.npz --init runs/kgid_foxpol/best.pt --side own --embed_k 96 \
    --out runs/t2dump_foxpol_own >> $L 2>&1 < /dev/null || { rc=$?; say "dump own rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/t2dump_foxpol_own/dump_meta.json ] || { say "dump own paused"; exit 0; }
  say "dump own done"
fi

if [ ! -f runs/t2dump_foxpol_opp/dump_meta.json ]; then
  say "dump opp start"
  $PY seqoid.py dump --data task2_seq.npz --init runs/kgid_foxpol/best.pt --side opp --embed_k 96 \
    --out runs/t2dump_foxpol_opp >> $L 2>&1 < /dev/null || { rc=$?; say "dump opp rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/t2dump_foxpol_opp/dump_meta.json ] || { say "dump opp paused"; exit 0; }
  say "dump opp done"
fi

# 2. Train SeqAgg v2 & v2b on fast NVMe dump (ALL 7,903 classes, margin=0.30)
train_s() {
  local name=$1 d=$2 ah=$3 bs=$4
  [ -f runs/$name/train_done.json ] && return 0
  say "train $name start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump runs/t2dump_foxpol_own \
    --no_tok --d $d --layers 6 --att_heads $ah --geo --bs $bs --margin 0.30 \
    --lr 3e-4 --w_lr 1e-3 --epochs 12 --out runs/$name >> $L 2>&1 < /dev/null \
    || { rc=$?; say "train $name rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/$name/train_done.json ] || { say "train $name paused"; exit 0; }
  say "train $name done"
}

train_s seqoid_fp_v2  384 4 512
train_s seqoid_fp_v2b 512 8 384

for run in seqoid_fp_v2 seqoid_fp_v2b; do
  if [ ! -f runs/$run/pred_trall_opp_7.npz ]; then
    say "embed $run start"
    $PY seqoid.py embed --data task2_seq.npz --players task2_player.npy \
      --dump_own runs/t2dump_foxpol_own --dump_opp runs/t2dump_foxpol_opp \
      --sets ho,valq_opp,test_opp,trall_opp_0,trall_opp_1,trall_opp_2,trall_opp_3,trall_opp_4,trall_opp_5,trall_opp_6,trall_opp_7 \
      --out runs/$run >> $L 2>&1 < /dev/null || { rc=$?; say "embed $run rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
    say "embed $run done"
  fi
done

# 3. Build cosine-averaged features (fp_v2b + fp_v2)
RUNS="runs/seqoid_fp_v2b,runs/seqoid_fp_v2"
for kk in 100:1.0 75:0.75 50:0.5; do k=${kk%%:*}; kv=${kk##*:}
  [ -e setkfl/soid_fp_k$k.npz ] || {
    say "oppfeat_ens fp k$k start"
    $PY oppfeat_ens.py --runs "$RUNS" --keep $kv --out setkfl/soid_fp_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/soid_fp_tmp.npz setkfl/soid_fp_k$k.npz || { say "oppfeat_ens fp k$k failed"; exit 1; }
  }
done

# 4. Train 4 SplitNet groups
cd setkfl
L=../runs/seqoid_foxpol.log
B="--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256"
run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/seqoid_fp/DONE_$tag ] && return 0
  mkdir -p runs/seqoid_fp/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/seqoid_fp/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s $B --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/seqoid_fp/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/seqoid_fp/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group fp_attmix --oid soid_fp_k100.npz,soid_fp_k75.npz,soid_fp_k50.npz --oid_eval soid_fp_k75.npz,soid_fp_k100.npz,soid_fp_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group fp_att100 --oid soid_fp_k100.npz --oid_eval soid_fp_k100.npz,soid_fp_k75.npz,soid_fp_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group fp_att75  --oid soid_fp_k75.npz  --oid_eval soid_fp_k75.npz,soid_fp_k100.npz,soid_fp_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group fp_mha4   --oid soid_fp_k75.npz  --oid_eval soid_fp_k75.npz,soid_fp_k100.npz,soid_fp_k50.npz --oid_stream opp --oid_pool mha4 || exit 1

say "ALL_DONE"
