#!/bin/bash
# E-155 (gpu5090-3): 3rd KataGo b18 trunk specifically fine-tuned on ALL 7,903 Task 2 players with margin=0.30!
# oppid.py train (freeze=8, K=16, games=24, margin=0.30, 3 ep, ~6.5GB VRAM) -> K=96 own+opp dump on NVMe
# -> SeqAgg v2b (d=512, L=6, att8, geo, m=0.30) + SeqAgg v2 (d=384, L=6, att4, geo, m=0.30) -> oppfeat_ens -> SplitNet!
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=4
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/oppid_fm03.log
mkdir -p runs
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

# 1. Train 7,903-class Task-2-native KataGo b18 trunk with margin=0.30 (resumable via ckpt.pt)
if [ ! -f runs/oppid_fm03/train_done.json ]; then
  say "train oppid_fm03 start"
  $PY oppid.py train --data task2_seq.npz --players task2_player.npy \
    --init runs/kgid1/best.pt --freeze 8 --K 16 --games 16 --margin 0.30 --epochs 3 \
    --out runs/oppid_fm03 >> $L 2>&1 < /dev/null || { rc=$?; say "train oppid_fm03 rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/oppid_fm03/train_done.json ] || { say "train oppid_fm03 paused"; exit 0; }
  say "train oppid_fm03 done"
fi

# 2. Dump own + opp K=96 on fast NVMe (resumable per 2000-game chunk)
if [ ! -f runs/t2dump_fm03_own/dump_meta.json ]; then
  say "dump own start"
  $PY seqoid.py dump --data task2_seq.npz --init runs/oppid_fm03/best.pt --side own --embed_k 96 \
    --out runs/t2dump_fm03_own >> $L 2>&1 < /dev/null || { rc=$?; say "dump own rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/t2dump_fm03_own/dump_meta.json ] || { say "dump own paused"; exit 0; }
  say "dump own done"
fi

if [ ! -f runs/t2dump_fm03_opp/dump_meta.json ]; then
  say "dump opp start"
  $PY seqoid.py dump --data task2_seq.npz --init runs/oppid_fm03/best.pt --side opp --embed_k 96 \
    --out runs/t2dump_fm03_opp >> $L 2>&1 < /dev/null || { rc=$?; say "dump opp rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/t2dump_fm03_opp/dump_meta.json ] || { say "dump opp paused"; exit 0; }
  say "dump opp done"
fi

# 3. Train SeqAgg v2 & v2b on oppid_fm03 dump (ALL 7,903 classes, margin=0.30)
train_s() {
  local name=$1 d=$2 ah=$3 bs=$4
  [ -f runs/$name/train_done.json ] && return 0
  say "train $name start"
  $PY seqoid.py train --data task2_seq.npz --players task2_player.npy --dump runs/t2dump_fm03_own \
    --no_tok --d $d --layers 6 --att_heads $ah --geo --bs $bs --margin 0.30 \
    --lr 3e-4 --w_lr 1e-3 --epochs 12 --out runs/$name >> $L 2>&1 < /dev/null \
    || { rc=$?; say "train $name rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
  [ -f runs/$name/train_done.json ] || { say "train $name paused"; exit 0; }
  say "train $name done"
}

train_s seqoid_fm03_v2  384 4 512
train_s seqoid_fm03_v2b 512 8 384

for run in seqoid_fm03_v2 seqoid_fm03_v2b; do
  if [ ! -f runs/$run/pred_trall_opp_7.npz ]; then
    say "embed $run start"
    $PY seqoid.py embed --data task2_seq.npz --players task2_player.npy \
      --dump_own runs/t2dump_fm03_own --dump_opp runs/t2dump_fm03_opp \
      --sets ho,valq_opp,test_opp,trall_opp_0,trall_opp_1,trall_opp_2,trall_opp_3,trall_opp_4,trall_opp_5,trall_opp_6,trall_opp_7 \
      --out runs/$run >> $L 2>&1 < /dev/null || { rc=$?; say "embed $run rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
    say "embed $run done"
  fi
done

# 4. Build cosine-averaged features (fm03_v2 + fm03_v2b) AND cross-trunk 8-model ensemble (+ 6 kgid1 models!)
for pair in "fm03:runs/seqoid_fm03_v2b,runs/seqoid_fm03_v2" \
            "xtrunk8:runs/seqoid_fm03_v2b,runs/seqoid_fm03_v2,runs/seqoid_v2b_m03,runs/seqoid_v2s1_m03,runs/seqoid_v2s2_m03,runs/seqoid_v2s3_m03,runs/seqoid_v2b_f,runs/seqoid_v2_f"; do
  tag=${pair%%:*}; runs_str=${pair#*:}
  for kk in 100:1.0 75:0.75 50:0.5; do k=${kk%%:*}; kv=${kk##*:}
    [ -e setkfl/soid_${tag}_k$k.npz ] || {
      say "oppfeat_ens $tag k$k start"
      $PY oppfeat_ens.py --runs "$runs_str" --keep $kv --out setkfl/soid_${tag}_tmp.npz >> $L 2>&1 < /dev/null \
        && mv setkfl/soid_${tag}_tmp.npz setkfl/soid_${tag}_k$k.npz || { say "oppfeat_ens $tag k$k failed"; exit 1; }
    }
  done
done

# 5. Train SplitNet groups on xtrunk8 (8-model CROSS-TRUNK cosine ensemble!) and fm03
cd setkfl
L=../runs/oppid_fm03.log
B="--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256"
run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/seqoid_fm03/DONE_$tag ] && return 0
  mkdir -p runs/seqoid_fm03/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/seqoid_fm03/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s $B --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/seqoid_fm03/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/seqoid_fm03/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group xt8_attmix --oid soid_xtrunk8_k100.npz,soid_xtrunk8_k75.npz,soid_xtrunk8_k50.npz --oid_eval soid_xtrunk8_k75.npz,soid_xtrunk8_k100.npz,soid_xtrunk8_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group xt8_att100 --oid soid_xtrunk8_k100.npz --oid_eval soid_xtrunk8_k100.npz,soid_xtrunk8_k75.npz,soid_xtrunk8_k50.npz --oid_stream opp --oid_pool att || exit 1
run_group xt8_mha4   --oid soid_xtrunk8_k75.npz  --oid_eval soid_xtrunk8_k75.npz,soid_xtrunk8_k100.npz,soid_xtrunk8_k50.npz --oid_stream opp --oid_pool mha4 || exit 1
run_group fm03_attmix --oid soid_fm03_k100.npz,soid_fm03_k75.npz,soid_fm03_k50.npz --oid_eval soid_fm03_k75.npz,soid_fm03_k100.npz,soid_fm03_k50.npz --oid_stream opp --oid_pool att || exit 1

say "ALL_DONE"
