#!/usr/bin/env bash
set -euo pipefail
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python

# Step 1: Build 6-model dual-trunk (fp5 + ogf1, 100% independent of kgid1!)
FPOGF="runs/seqoid_fp_v2,runs/seqoid_fp_v2b,runs/seqoid_fp_s0_m03,runs/seqoid_fp_s1_m03,runs/seqoid_fp_s2_m03,runs/seqoid_og_f"
for kk in 100:1.0 75:0.75 50:0.5; do
  k=${kk%%:*}; kv=${kk##*:}
  if [ ! -f "setkfl/soid_fp5ogf1_v3_k${k}.npz" ]; then
    echo "=== [$(date +%H:%M:%S)] BUILD soid_fp5ogf1_v3_k${k} ==="
    $PY -u oppfeat_ens_v2.py --runs "$FPOGF" --keep "$kv" \
      --csls_alpha 0.30 --rematch_th 0.48 --winlead setkfl/winlead_k8.npz \
      --out "setkfl/soid_fp5ogf1_v3_k${k}.tmp.npz"
    mv "setkfl/soid_fp5ogf1_v3_k${k}.tmp.npz" "setkfl/soid_fp5ogf1_v3_k${k}.npz"
  fi
done

cd ~/side_projects/aicup-go-task2/setkfl
BASE="runs/e172_fp5ogf1"
mkdir -p "$BASE"

agg_group() {
  local g="$1"
  $PY - "$BASE/$g" <<'PY'
import sys, numpy as np
from pathlib import Path
p = Path(sys.argv[1])
files = sorted(p.glob("*/pred.npz"))
res = {}
for k in ["val_logp", "public_logp", "private_logp"]:
    ps = np.mean([np.exp(np.load(f)[k].astype(np.float64)) for f in files], axis=0)
    res[k] = np.log(np.clip(ps, 1e-12, 1.0)).astype(np.float32)
np.savez(f"{p}_ens.npz", **res)
print(f"AGG {p.name}: n={len(files)} done", flush=True)
PY
}

run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f "$BASE/DONE_$tag" ] && { echo "SKIP $tag"; return 0; }
  mkdir -p "$BASE/$tag"
  for ds in set_pfkfla.npz set_pfkfxa.npz set_pfkfxza.npz; do
    stem="${ds%.npz}"
    for s in 0 1 2 3 4 5 6 7 8 9; do
      out="$BASE/$tag/${stem}_s${s}"
      [ -f "$out/pred.npz" ] && continue
      $PY -u ../setmodel.py --data "$ds" --emb set_emb.npz \
        --stream split --epochs 12 --steps 200 --layers 0 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256 \
        --seed "$((200 + s))" --out "$out" $extra > "${out}.log" 2>&1
    done
  done
  agg_group "$tag"
  touch "$BASE/DONE_$tag"
}

O_MIX="--oid soid_fp5ogf1_v3_k100.npz,soid_fp5ogf1_v3_k75.npz,soid_fp5ogf1_v3_k50.npz"

echo "=== [$(date +%H:%M:%S)] E-172 START ==="
run_group fp5ogf1_v3_pairmix_d256  "--d 256 $O_MIX --oid_stream paired --oid_pool att"
run_group fp5ogf1_v3_attmix_d256   "--d 256 $O_MIX --oid_stream opp --oid_pool att"
run_group fp5ogf1_v3_sord_d384     "--d 384 --loss sord $O_MIX --oid_stream paired --oid_pool att"
run_group fp5ogf1_v3_expscore_d256 "--d 256 --loss expscore $O_MIX --oid_stream paired --oid_pool att"
run_group fp5ogf1_v3_mha4_d256     "--d 256 $O_MIX --oid_stream paired --oid_pool mha4"
run_group fp5ogf1_v3_tf1_d256      "--d 256 $O_MIX --oid_stream paired --oid_pool tf1"
echo "=== [$(date +%H:%M:%S)] E-172 ALL_DONE ==="
