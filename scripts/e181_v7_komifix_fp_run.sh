#!/usr/bin/env bash
set -euo pipefail
cd ~/side_projects/aicup-go-task2/setkfl
PY=~/venvs/gtzan/bin/python
BASE="runs/e181_v7_fp5og1"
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

agg_aug5f() {
  local g="$1"
  $PY - "$BASE/$g" <<'PY'
import sys, numpy as np
from pathlib import Path
p = Path(sys.argv[1])
qf = np.load("valaug.npz")["q_fold"]
oof_p = np.zeros((4000, 10), np.float64)
pub_ps, pri_ps = [], []
n_tot = 0
for fold in range(5):
    files = sorted(p.glob(f"*_f{fold}_s*/pred.npz"))
    if not files:
        continue
    n_tot += len(files)
    vp = np.mean([np.exp(np.load(f)["val_logp"].astype(np.float64)) for f in files], axis=0)
    pp = np.mean([np.exp(np.load(f)["public_logp"].astype(np.float64)) for f in files], axis=0)
    rp = np.mean([np.exp(np.load(f)["private_logp"].astype(np.float64)) for f in files], axis=0)
    m = (qf == fold)
    oof_p[m] = vp[m]
    pub_ps.append(pp); pri_ps.append(rp)
np.savez(
    f"{p}_ens.npz",
    val_logp=np.log(np.clip(oof_p, 1e-12, 1.0)).astype(np.float32),
    public_logp=np.log(np.clip(np.mean(pub_ps, axis=0), 1e-12, 1.0)).astype(np.float32),
    private_logp=np.log(np.clip(np.mean(pri_ps, axis=0), 1e-12, 1.0)).astype(np.float32),
)
print(f"AGG_AUG5F {p.name}: n={n_tot} folds={len(pub_ps)} done", flush=True)
PY
}

run_std() {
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
      --seed "$((900 + s))" --out "$out" '"$extra"' > "${out}.log" 2>&1
  ' _
  agg_group "$tag"
  touch "$BASE/DONE_$tag"
}

run_aug5f() {
  local tag="$1"; shift
  local extra="$*"
  [ -f "$BASE/DONE_$tag" ] && { echo "SKIP $tag"; return 0; }
  mkdir -p "$BASE/$tag"
  local jobs=()
  for ds in set_pfkfla.npz set_pfkfxa.npz set_pfkfxza.npz; do
    stem="${ds%.npz}"
    for f in 0 1 2 3 4; do
      for s in 0 1 2 3 4; do
        out="$BASE/$tag/${stem}_f${f}_s${s}"
        [ -f "$out/pred.npz" ] && continue
        jobs+=("$ds $out $f $s")
      done
    done
  done
  printf '%s\n' "${jobs[@]}" | xargs -r -n 4 -P 2 bash -c '
    ds="$1"; out="$2"; f="$3"; s="$4"
    ~/venvs/gtzan/bin/python -u ../setmodel.py --data "$ds" --emb set_emb.npz \
      --aug valaug.npz --aug_fold "$f" --allow_aug_oid \
      --stream split --epochs 15 --steps 300 --layers 0 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256 \
      --seed "$((950 + f * 10 + s))" --out "$out" '"$extra"' > "${out}.log" 2>&1
  ' _
  agg_aug5f "$tag"
  touch "$BASE/DONE_$tag"
}

# soid_fp5og1_z_k{100,75,50}.npz ALREADY built on gpu5090 with HD=1 +6.5 Komi Fix + Z-Norm + self_cls Fix!
OZ="--oid soid_fp5og1_z_k100.npz,soid_fp5og1_z_k75.npz,soid_fp5og1_z_k50.npz"

echo "=== [$(date +%H:%M:%S)] E-181 TRAIN v7 Trunk2+3 (soid_fp5og1_z: CosFace W + Z-Norm + HD=1 Komi Fix) ==="
run_std   v7_fp5og1z_pairmix_d256 "--d 256 $OZ --oid_stream paired --oid_pool att"
run_std   v7_fp5og1z_attmix_d256  "--d 256 $OZ --oid_stream opp --oid_pool att"
run_std   v7_fp5og1z_mha4_d256    "--d 256 $OZ --oid_stream paired --oid_pool mha4"
run_aug5f v7_fp5og1z_aug5f_pmix   "--d 256 $OZ --oid_stream paired --oid_pool att"
run_aug5f v7_fp5og1z_aug5f_mha4   "--d 256 $OZ --oid_stream paired --oid_pool mha4"
echo "=== [$(date +%H:%M:%S)] E-181 ALL_DONE ==="
