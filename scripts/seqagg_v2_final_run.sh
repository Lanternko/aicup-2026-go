#!/bin/bash
set -e
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
EV=~/side_projects/aicup-go-t1eval
T1=../aicup-go-task1
LOG=runs/seqagg_v2_final_orch.log
log() { echo "$(date -Iseconds) $*" | tee -a $LOG; }

log "start Part A (fullft with H1) + Part B (s3_m03 + v2b_s1) + Part C (all6ft & all6_fullft)"

ft_only() {  # src, dst, seed, excl_flag, arch_flags
  src=$1; dst=$2; sd=$3; excl=$4; shift 4; arch="$*"
  BC="--seq $T1/task1v2_seq.npz --h1 H1_folds.npz --dump runs/kgid1 --epochs 3 --no_tok --save_last $arch"
  [ "$excl" != "NONE" ] && BC="$BC --exclude $excl"
  LF=runs/seqagg_${dst}.log
  if ! { [ -e runs/seqagg_${dst}/best.pt ] && grep -q "best H1" $LF 2>/dev/null; }; then
    $PY seqagg.py train $BC --init runs/seqagg_${src}/best.pt --lr 3e-5 --w_lr 3e-4 --seed $sd --out runs/seqagg_${dst} >> $LF 2>&1 < /dev/null
    if tail -n 1 $LF | grep -q "rerun to continue"; then log "paused at $dst (SIGTERM)"; exit 0; fi
    log "$dst train: $(grep 'best H1' $LF | tail -n 1)"
  fi
  if [ ! -e runs/seqagg_${dst}/emb.npz ]; then
    $PY seqagg.py embed $BC --out runs/seqagg_${dst} >> $LF 2>&1 < /dev/null
    log "$dst embed: $(grep 'H1 emb-only' $LF | tail -n 1)"
  fi
}

pretrain_and_ft() {  # tag, seed, arch_flags
  tag=$1; sd=$2; shift 2; arch="$*"
  B44="--seq $T1/task1v2_seq_fox44k.npz --exclude $T1/excl_H1_rows.npy --h1 H1_folds.npz --dump runs/kgid1fox44k --epochs 10 --fox --no_tok --save_last $arch"
  LL=runs/seqagg_${tag}.log
  if ! { [ -e runs/seqagg_${tag}/best.pt ] && grep -q "best H1" $LL 2>/dev/null; }; then
    $PY seqagg.py train $B44 --seed $sd --out runs/seqagg_${tag} >> $LL 2>&1 < /dev/null
    if tail -n 1 $LL | grep -q "rerun to continue"; then log "paused at $tag (SIGTERM)"; exit 0; fi
    log "$tag train: $(grep 'best H1' $LL | tail -n 1)"
  fi
  if [ ! -e runs/seqagg_${tag}/emb.npz ]; then
    $PY seqagg.py embed $B44 --out runs/seqagg_${tag} >> $LL 2>&1 < /dev/null
    log "$tag embed: $(grep 'H1 emb-only' $LL | tail -n 1)"
  fi
  ft_only $tag "${tag}ft" $sd "$T1/excl_H1_rows.npy" $arch
  ft_only $tag "${tag}_fullft" $sd "NONE" $arch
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

cand() {
  n=$1; C=$EV/runs/candloo_v2f_${n}.log
  [ -e $C ] && grep -q "^done" $C && return 0
  mkdir -p $EV/runs/seqagg_${n} && cp runs/seqagg_${n}/emb.npz $EV/runs/seqagg_${n}/emb.npz
  ( cd $EV && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ~/venvs/aicup-t1/bin/python -m task1.candloo \
      --kgid runs/seqagg_${n}/emb.npz --emb2 --w 0.25 --jos --save runs/joseki/cl_${n}_jos.npz > $C 2>&1 < /dev/null )
  log "$n candloo: $(grep -A1 -E '^== ' $C | grep -vE '^--' | tr -s ' ' | tr '\n' ' ' | cut -c1-600)"
  ( cd $EV && ~/venvs/aicup-t1/bin/python - $n <<"EOF"
import sys, numpy as np
n = sys.argv[1]
b = np.load(f"runs/joseki/cl_{n}_jos.npz")
for ref_name, ref_path in [("fox44kavg3+jos", "runs/joseki/cl_fox44kavg3_jos.npz"),
                           ("v2_all4ft+jos", "runs/joseki/cl_v2_all4ft_jos.npz")]:
    a = np.load(ref_path)
    out = []
    for k in a.files:
        d = b[k] - a[k]
        out.append(f"{k} {d.mean():+.4f}+-{d.std()/np.sqrt(len(d)):.4f}")
    dp = np.concatenate([b[k] - a[k] for k in ("publ", "priv")])
    print(f"{n} vs {ref_name}: " + " ".join(out) + f" | pub+priv {dp.mean():+.4f}+-{dp.std()/np.sqrt(len(dp)):.4f}")
EOF
  ) >> $LOG 2>&1
}

# Part A: full-data comp FT (including H1's 823 players, group 1 untouched) on all 4 existing v2/v2b models
ft_only v2_44k_s0  v2_44k_s0_fullft  0 NONE --d 384 --layers 6 --att_heads 4 --geo
ft_only v2_44k_s1  v2_44k_s1_fullft  1 NONE --d 384 --layers 6 --att_heads 4 --geo
ft_only v2_44k_s2  v2_44k_s2_fullft  2 NONE --d 384 --layers 6 --att_heads 4 --geo
ft_only v2b_44k_s0 v2b_44k_s0_fullft 0 NONE --d 512 --layers 6 --att_heads 8 --geo

avg v2_all4_fullft v2_44k_s0_fullft v2_44k_s1_fullft v2_44k_s2_fullft v2b_44k_s0_fullft
cand v2_all4_fullft

# Part B: 2 more diverse models (margin 0.3 + v2b seed 1)
pretrain_and_ft v2_44k_s3m03 3 --d 384 --layers 6 --att_heads 4 --geo --margin 0.3
cand v2_44k_s3m03ft

pretrain_and_ft v2b_44k_s1 1 --d 512 --layers 6 --att_heads 8 --geo
cand v2b_44k_s1ft

# Part C: 6-model ensembles (dev-clean and full-data)
avg v2_all6ft v2_44kft_s0 v2_44k_s1ft v2_44k_s2ft v2_44k_s3m03ft v2b_44k_s0ft v2b_44k_s1ft
cand v2_all6ft

avg v2_all6_fullft v2_44k_s0_fullft v2_44k_s1_fullft v2_44k_s2_fullft v2_44k_s3m03_fullft v2b_44k_s0_fullft v2b_44k_s1_fullft
cand v2_all6_fullft

log "all done"
