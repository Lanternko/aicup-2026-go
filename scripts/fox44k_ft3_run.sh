#!/bin/bash
set -e
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
EV=~/side_projects/aicup-go-t1eval
T1=../aicup-go-task1
LOG=runs/fox44k_ft3_orch.log
log() { echo "$(date -Iseconds) $*" | tee -a $LOG; }

LR=${1:-3e-5}
WLR=${2:-3e-4}
EP=${3:-3}
log "start fox44k+13k fine-tune lr=$LR w_lr=$WLR ep=$EP"

B="--seq $T1/task1v2_seq.npz --exclude $T1/excl_H1_rows.npy --h1 H1_folds.npz --dump runs/kgid1 --epochs $EP --save_last --no_tok"

ft() {  # src_name, dst_name, seed
  src=$1; dst=$2; sd=$3
  LL=runs/seqagg_${dst}.log
  if ! { [ -e runs/seqagg_${dst}/best.pt ] && grep -q "best H1" $LL 2>/dev/null; }; then
    $PY seqagg.py train $B --init runs/seqagg_${src}/best.pt --lr $LR --w_lr $WLR --seed $sd --out runs/seqagg_${dst} >> $LL 2>&1 < /dev/null
    log "$dst train: $(grep 'best H1' $LL | tail -n 1)"
  fi
  if [ ! -e runs/seqagg_${dst}/emb.npz ]; then
    $PY seqagg.py embed $B --out runs/seqagg_${dst} >> $LL 2>&1 < /dev/null
    log "$dst embed: $(grep 'H1 emb-only' $LL | tail -n 1)"
  fi
}

avg() {  # out_name, members...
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
np.savez_compressed(f"runs/seqagg_{o}/emb.tmp.npz", rows=rows, emb=(E / len(zs)).astype(np.float16), epoch=3)
os.replace(f"runs/seqagg_{o}/emb.tmp.npz", f"runs/seqagg_{o}/emb.npz")
print(o, "written from", names)
EOF
}

cand() {  # name
  n=$1; C=$EV/runs/candloo_ft_${n}.log
  mkdir -p $EV/runs/seqagg_${n} && cp runs/seqagg_${n}/emb.npz $EV/runs/seqagg_${n}/emb.npz
  ( cd $EV && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ~/venvs/aicup-t1/bin/python -m task1.candloo \
      --kgid runs/seqagg_${n}/emb.npz --emb2 --w 0.25 --jos --save runs/joseki/cl_${n}_jos.npz > $C 2>&1 < /dev/null )
  log "$n candloo: $(grep -A1 -E '^== ' $C | grep -vE '^--' | tr -s ' ' | tr '\n' ' ' | cut -c1-600)"
  ( cd $EV && ~/venvs/aicup-t1/bin/python - $n <<"EOF"
import sys, numpy as np
n = sys.argv[1]
b = np.load(f"runs/joseki/cl_{n}_jos.npz")
for ref_name, ref_path in [("fox44kavg3+jos", "runs/joseki/cl_fox44kavg3_jos.npz"),
                           ("fox13kavg3+jos", "runs/joseki/cl_fox13kavg3_jos.npz")]:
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

ft fox44k    fox44kft_s0 0
ft fox44k_s1 fox44kft_s1 1
ft fox44k_s2 fox44kft_s2 2
avg fox44kft_avg3 fox44kft_s0 fox44kft_s1 fox44kft_s2
cand fox44kft_avg3

avg fox44k_mix6 fox44k fox44k_s1 fox44k_s2 fox44kft_s0 fox44kft_s1 fox44kft_s2
cand fox44k_mix6

ft fox13k    fox13kft_s0 0
ft fox13k_s1 fox13kft_s1 1
ft fox13k_s2 fox13kft_s2 2
avg fox13kft_avg3 fox13kft_s0 fox13kft_s1 fox13kft_s2
cand fox13kft_avg3

avg foxft_avg6 fox44kft_s0 fox44kft_s1 fox44kft_s2 fox13kft_s0 fox13kft_s1 fox13kft_s2
cand foxft_avg6

log "all done"
