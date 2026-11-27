#!/usr/bin/env bash
set -euo pipefail
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python

RUNS9="runs/seqoid_v2b_m03,runs/seqoid_v2s1_m03,runs/seqoid_v2s2_m03,runs/seqoid_v2s3_m03,runs/seqoid_v2_f,runs/seqoid_v2b_f,runs/seqoid_zs_sub3_8L_s0,runs/seqoid_zs_sub3_8L_s1,runs/seqoid_zs_sub3_8L_s2"
WTS9="0.12,0.12,0.12,0.12,0.10,0.10,0.107,0.107,0.106"
RUNS6="runs/seqoid_v2b_m03,runs/seqoid_v2s1_m03,runs/seqoid_v2s2_m03,runs/seqoid_v2s3_m03,runs/seqoid_v2_f,runs/seqoid_v2b_f"

echo "=== [$(date +%H:%M:%S)] E-178 BUILD soid_v6 (Same-Color Dual Proto + Top-32 Game-Max HGB + HD=1 Komi Fix) ==="
for kk in 100:1.0 75:0.75 50:0.5; do
  k=${kk%%:*}; kv=${kk##*:}
  if [ ! -f "setkfl/soid_v6_k1_9m_k${k}.npz" ]; then
    echo "--- build soid_v6_k1_9m_k${k} ---"
    $PY -u oppfeat_v6_pairwise.py --runs "$RUNS9" --weights "$WTS9" --znorm --keep "$kv" \
      --csls_alpha 0.30 --winlead setkfl/winlead_k8.npz --topk 32 \
      --out "setkfl/soid_v6_k1_9m_k${k}.tmp.npz"
    mv "setkfl/soid_v6_k1_9m_k${k}.tmp.npz" "setkfl/soid_v6_k1_9m_k${k}.npz"
  fi
  if [ ! -f "setkfl/soid_v6_k1_6m_k${k}.npz" ]; then
    echo "--- build soid_v6_k1_6m_k${k} ---"
    $PY -u oppfeat_v6_pairwise.py --runs "$RUNS6" --znorm --keep "$kv" \
      --csls_alpha 0.30 --winlead setkfl/winlead_k8.npz --topk 32 \
      --out "setkfl/soid_v6_k1_6m_k${k}.tmp.npz"
    mv "setkfl/soid_v6_k1_6m_k${k}.tmp.npz" "setkfl/soid_v6_k1_6m_k${k}.npz"
  fi
done

cd ~/side_projects/aicup-go-task2/setkfl
BASE="runs/e178_v6_k1"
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
  local jobs=()
  for ds in set_pfkfla.npz set_pfkfxa.npz set_pfkfxza.npz; do
    stem="${ds%.npz}"
    for s in 0 1 2 3 4 5 6 7 8 9; do
      out="$BASE/$tag/${stem}_s${s}"
      [ -f "$out/pred.npz" ] && continue
      jobs+=("$ds $out $s")
    done
  done
  printf '%s\n' "${jobs[@]}" | xargs -r -n 3 -P 2 bash -c '
    ds="$1"; out="$2"; s="$3"
    ~/venvs/gtzan/bin/python -u ../setmodel.py --data "$ds" --emb set_emb.npz \
      --stream split --epochs 15 --steps 300 --layers 0 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256 \
      --seed "$((500 + s))" --out "$out" '"$extra"' > "${out}.log" 2>&1
  ' _
  agg_group "$tag"
  touch "$BASE/DONE_$tag"
}

O9="--oid soid_v6_k1_9m_k100.npz,soid_v6_k1_9m_k75.npz,soid_v6_k1_9m_k50.npz"
O6="--oid soid_v6_k1_6m_k100.npz,soid_v6_k1_6m_k75.npz,soid_v6_k1_6m_k50.npz"

echo "=== [$(date +%H:%M:%S)] E-178 TRAIN SplitNet on soid_v6 (epochs=15, steps=300, clean set_emb.npz) ==="
run_group v6_k1_9m_pairmix_d256 "--d 256 $O9 --oid_stream paired --oid_pool att"
run_group v6_k1_9m_attmix_d256  "--d 256 $O9 --oid_stream opp --oid_pool att"
run_group v6_k1_9m_mha4_d256    "--d 256 $O9 --oid_stream paired --oid_pool mha4"
run_group v6_k1_6m_pairmix_d256 "--d 256 $O6 --oid_stream paired --oid_pool att"
echo "=== [$(date +%H:%M:%S)] E-178 ALL_DONE ==="
