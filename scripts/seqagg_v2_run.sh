#!/bin/bash
set -e
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
EV=~/side_projects/aicup-go-t1eval
T1=../aicup-go-task1
LOG=runs/seqagg_v2_orch.log
log() { echo "$(date -Iseconds) $*" | tee -a $LOG; }

log "start seqagg v2 (d=384, layers=6, att_heads=4, geo) on fox44k + comp FT"
ARCH="--d 384 --layers 6 --att_heads 4 --geo --no_tok --save_last"

# 1. Pretrain on fox44k (10 epochs, resumable)
B44="--seq $T1/task1v2_seq_fox44k.npz --exclude $T1/excl_H1_rows.npy --h1 H1_folds.npz --dump runs/kgid1fox44k --epochs 10 --fox $ARCH"
LL=runs/seqagg_v2_44k_s0.log
if ! { [ -e runs/seqagg_v2_44k_s0/best.pt ] && grep -q "best H1" $LL 2>/dev/null; }; then
  $PY seqagg.py train $B44 --seed 0 --out runs/seqagg_v2_44k_s0 >> $LL 2>&1 < /dev/null
  if tail -n 1 $LL | grep -q "rerun to continue"; then log "paused at v2_44k_s0 (SIGTERM)"; exit 0; fi
  log "v2_44k_s0 train: $(grep 'best H1' $LL | tail -n 1)"
fi
if [ ! -e runs/seqagg_v2_44k_s0/emb.npz ]; then
  $PY seqagg.py embed $B44 --out runs/seqagg_v2_44k_s0 >> $LL 2>&1 < /dev/null
  log "v2_44k_s0 embed: $(grep 'H1 emb-only' $LL | tail -n 1)"
fi

# 2. Comp-only fine-tune (3 epochs, lr=3e-5)
BC="--seq $T1/task1v2_seq.npz --exclude $T1/excl_H1_rows.npy --h1 H1_folds.npz --dump runs/kgid1 --epochs 3 $ARCH"
LF=runs/seqagg_v2_44kft_s0.log
if ! { [ -e runs/seqagg_v2_44kft_s0/best.pt ] && grep -q "best H1" $LF 2>/dev/null; }; then
  $PY seqagg.py train $BC --init runs/seqagg_v2_44k_s0/best.pt --lr 3e-5 --w_lr 3e-4 --seed 0 --out runs/seqagg_v2_44kft_s0 >> $LF 2>&1 < /dev/null
  if tail -n 1 $LF | grep -q "rerun to continue"; then log "paused at v2_44kft_s0 (SIGTERM)"; exit 0; fi
  log "v2_44kft_s0 train: $(grep 'best H1' $LF | tail -n 1)"
fi
if [ ! -e runs/seqagg_v2_44kft_s0/emb.npz ]; then
  $PY seqagg.py embed $BC --out runs/seqagg_v2_44kft_s0 >> $LF 2>&1 < /dev/null
  log "v2_44kft_s0 embed: $(grep 'H1 emb-only' $LF | tail -n 1)"
fi

# 3. Blend v2_44kft_s0 with existing fox44k_mix6 and evaluate via candloo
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
  n=$1; C=$EV/runs/candloo_v2_${n}.log
  mkdir -p $EV/runs/seqagg_${n} && cp runs/seqagg_${n}/emb.npz $EV/runs/seqagg_${n}/emb.npz
  ( cd $EV && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ~/venvs/aicup-t1/bin/python -m task1.candloo \
      --kgid runs/seqagg_${n}/emb.npz --emb2 --w 0.25 --jos --save runs/joseki/cl_${n}_jos.npz > $C 2>&1 < /dev/null )
  log "$n candloo: $(grep -A1 -E '^== ' $C | grep -vE '^--' | tr -s ' ' | tr '\n' ' ' | cut -c1-600)"
  ( cd $EV && ~/venvs/aicup-t1/bin/python - $n <<"EOF"
import sys, numpy as np
n = sys.argv[1]
b = np.load(f"runs/joseki/cl_{n}_jos.npz")
for ref_name, ref_path in [("fox44kavg3+jos", "runs/joseki/cl_fox44kavg3_jos.npz"),
                           ("fox44k_mix6+jos", "runs/joseki/cl_fox44k_mix6_jos.npz")]:
    a = np.load(ref_path)
    out = []
    for k in a.files:
        d = b[k] - a[k]
        out.append(f"{k} {d.mean():+.4f}+-{d.std()/np.sqrt(len(d)):.4f}")
    d3 = np.concatenate([b[k] - a[k] for k in a.files if k != "H1"])
    print(f"{n} vs {ref_name}: " + " ".join(out) + f" | 3-pool {d3.mean():+.4f}+-{d3.std()/np.sqrt(len(d3)):.4f}")
EOF
  ) >> $LOG 2>&1
}

cand v2_44k_s0
cand v2_44kft_s0
avg v2_plus_mix fox44k fox44k_s1 fox44k_s2 fox44kft_s0 fox44kft_s1 fox44kft_s2 v2_44k_s0 v2_44kft_s0
cand v2_plus_mix

log "done"
