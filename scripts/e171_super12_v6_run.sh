#!/usr/bin/env bash
set -euo pipefail
cd ~/side_projects/aicup-go-task2/setkfl
PY=~/venvs/gtzan/bin/python
BASE="runs/e171_aug5f_mega"
mkdir -p "$BASE"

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

run_aug5f() {
  local tag="$1"; local emb="$2"; local dss="$3"; shift 3
  local extra="$*"
  [ -f "$BASE/DONE_$tag" ] && { echo "SKIP $tag"; return 0; }
  mkdir -p "$BASE/$tag"
  local jobs=()
  for ds in $dss; do
    stem="${ds%.npz}"
    for f in 0 1 2 3 4; do
      for s in 0 1 2 3 4; do
        out="$BASE/$tag/${stem}_f${f}_s${s}"
        [ -f "$out/pred.npz" ] && continue
        jobs+=("$ds $out $f $s")
      done
    done
  done
  printf '%s\n' "${jobs[@]}" | xargs -r -n 4 -P 1 bash -c '
    ds="$1"; out="$2"; f="$3"; s="$4"
    ~/venvs/gtzan/bin/python -u ../setmodel.py --data "$ds" --emb "'"$emb"'" \
      --aug valaug.npz --aug_fold "$f" --allow_aug_oid \
      --stream split --epochs 12 --steps 220 --layers 0 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256 \
      --seed "$((300 + f * 10 + s))" --out "$out" '"$extra"' > "${out}.log" 2>&1
  ' _
  agg_aug5f "$tag"
  touch "$BASE/DONE_$tag"
}

OID6="--oid soid_ens6_v3_k100.npz,soid_ens6_v3_k75.npz,soid_ens6_v3_k50.npz"
OID9="--oid soid_k1_9m_v3_k100.npz,soid_k1_9m_v3_k75.npz,soid_k1_9m_v3_k50.npz"

echo "=== [$(date +%H:%M:%S)] E-171 AUG5F MEGA (P=1 SAFE) START ==="
run_aug5f ens6_aug5f_classic_pmix_d256  "set_emb.npz"  "set_pfkfla.npz set_pfkfxa.npz set_pfkfxza.npz" "--d 256 $OID6 --oid_stream paired --oid_pool att"
run_aug5f ens6_aug5f_classic_amix_d256  "set_emb.npz"  "set_pfkfla.npz set_pfkfxa.npz set_pfkfxza.npz" "--d 256 $OID6 --oid_stream opp --oid_pool att"
run_aug5f ens6_aug5f_newpol_pmix_d256   "set_embT.npz" "set_pfkfoxa.npz set_pfkflBa.npz set_pfkfxma.npz" "--d 256 $OID6 --oid_stream paired --oid_pool att"
run_aug5f ens6_aug5f_newpol_amix_d256   "set_embT.npz" "set_pfkfoxa.npz set_pfkflBa.npz set_pfkfxma.npz" "--d 256 $OID6 --oid_stream opp --oid_pool att"
run_aug5f ens6_aug5f_mha4_d256          "set_emb.npz"  "set_pfkfla.npz set_pfkfxa.npz set_pfkfxza.npz" "--d 256 $OID6 --oid_stream paired --oid_pool mha4"
run_aug5f k1_9m_aug5f_classic_pmix_d256 "set_emb.npz"  "set_pfkfla.npz set_pfkfxa.npz set_pfkfxza.npz" "--d 256 $OID9 --oid_stream paired --oid_pool att"
run_aug5f k1_9m_aug5f_mha4_d256         "set_emb.npz"  "set_pfkfla.npz set_pfkfxa.npz set_pfkfxza.npz" "--d 256 $OID9 --oid_stream paired --oid_pool mha4"
run_aug5f k1_9m_aug5f_newpol_amix_d256  "set_embT.npz" "set_pfkfoxa.npz set_pfkflBa.npz set_pfkfxma.npz" "--d 256 $OID9 --oid_stream opp --oid_pool att"
run_aug5f ens6_aug5f_sord_d384          "set_embT.npz" "set_pfkfoxa.npz set_pfkflBa.npz" "--d 384 --loss sord $OID6 --oid_stream paired --oid_pool att"
run_aug5f ens6_aug5f_expscore_d256      "set_embT.npz" "set_pfkfoxa.npz set_pfkflBa.npz" "--d 256 --loss expscore $OID6 --oid_stream paired --oid_pool att"
echo "=== [$(date +%H:%M:%S)] E-171 AUG5F MEGA ALL_DONE ==="
