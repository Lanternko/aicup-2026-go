#!/usr/bin/env bash
set -euo pipefail
cd ~/side_projects/aicup-go-task2/setkfl
PY=~/venvs/gtzan/bin/python
BASE="runs/e170_fp5_ogf_div"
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
        --seed "$((100 + s))" --out "$out" $extra > "${out}.log" 2>&1
    done
  done
  agg_group "$tag"
  touch "$BASE/DONE_$tag"
}

echo "=== [$(date +%H:%M:%S)] E-170 START ==="
run_group fp5_v3_sord_d384     "--d 384 --loss sord     --oid soid_fp5_v3_k100.npz,soid_fp5_v3_k75.npz,soid_fp5_v3_k50.npz --oid_stream paired --oid_pool att"
run_group ogf_v3_sord_d384     "--d 384 --loss sord     --oid soid_ogf_v3_k100.npz,soid_ogf_v3_k75.npz,soid_ogf_v3_k50.npz --oid_stream paired --oid_pool att"
run_group fp5_v3_expscore_d256 "--d 256 --loss expscore --oid soid_fp5_v3_k100.npz,soid_fp5_v3_k75.npz,soid_fp5_v3_k50.npz --oid_stream paired --oid_pool att"
run_group ogf_v3_expscore_d256 "--d 256 --loss expscore --oid soid_ogf_v3_k100.npz,soid_ogf_v3_k75.npz,soid_ogf_v3_k50.npz --oid_stream paired --oid_pool att"
echo "=== [$(date +%H:%M:%S)] E-170 ALL_DONE ==="
