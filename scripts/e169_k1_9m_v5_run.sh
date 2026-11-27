#!/usr/bin/env bash
set -euo pipefail
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python

# Step 0: Build 7,903-class gallery prototype classes.npz for zero-shot sub3_8L_s{0,1,2} (from pred_trall_own_* + pred_valall_own)
$PY - <<'PY'
import numpy as np
from pathlib import Path
ref = np.load("runs/seqoid_v2b_m03/classes.npz")
cls_players = ref["cls_players"]
ho = ref["ho"]
ho_lab = ref["ho_lab"]
player = np.load("task2_player.npy")
cls_of = np.full(int(player.max()) + 2, -1, np.int64)
cls_of[cls_players] = np.arange(len(cls_players))
ho_set = set(ho.tolist())

for s in (0, 1, 2):
    d = Path(f"runs/seqoid_zs_sub3_8L_s{s}")
    cpath = d / "classes.npz"
    hpath = d / "pred_ho.npz"
    if len(np.load(cpath)["cls_players"]) == len(cls_players) and len(np.load(hpath)["rows"]) == len(ho):
        print(f"{d}: already {len(cls_players)} classes & {len(ho)} ho rows")
        continue
    W = np.zeros((len(cls_players), 256), np.float64)
    ho_emb = np.zeros((len(ho), 256), np.float16)
    ho_pos = {int(r): i for i, r in enumerate(ho)}
    parts = [d / f"pred_trall_own_{j}.npz" for j in range(8)] + [d / "pred_valall_own.npz"]
    for p in parts:
        z = np.load(p)
        rows = z["rows"]
        emb = z["emb"]
        emb64 = emb.astype(np.float64)
        lab = cls_of[player[rows]]
        is_ho = np.isin(rows, ho)
        keep = (lab >= 0) & (~is_ho)
        np.add.at(W, lab[keep], emb64[keep])
        for r, e in zip(rows[is_ho], emb[is_ho]):
            ho_emb[ho_pos[int(r)]] = e
    W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-8
    W = W.astype(np.float32)
    he = ho_emb.astype(np.float32)
    he /= np.linalg.norm(he, axis=1, keepdims=True) + 1e-8
    top1 = ((he @ W.T).argmax(1) == ho_lab).mean()
    np.savez(d / "classes.tmp.npz", W=W, cls_players=cls_players, ho=ho, ho_lab=ho_lab, s=30.0, step=0, no_val=False)
    (d / "classes.tmp.npz").replace(cpath)
    np.savez(d / "pred_ho.tmp.npz", rows=ho, emb=ho_emb)
    (d / "pred_ho.tmp.npz").replace(hpath)
    print(f"{d}: upgraded to {len(cls_players)} classes & {len(ho)} ho rows (7903-cls ho_top1={top1:.4f})", flush=True)
PY

# Step 1: Build 9-model Super kgid1 ensemble (6 FT 6L + 3 Zero-Shot 8L SubCenter-3 44k-Fox!)
RUNS="runs/seqoid_v2b_m03,runs/seqoid_v2s1_m03,runs/seqoid_v2s2_m03,runs/seqoid_v2s3_m03,runs/seqoid_v2_f,runs/seqoid_v2b_f,runs/seqoid_zs_sub3_8L_s0,runs/seqoid_zs_sub3_8L_s1,runs/seqoid_zs_sub3_8L_s2"
for kk in 100:1.0 75:0.75 50:0.5; do
  k=${kk%%:*}; kv=${kk##*:}
  if [ ! -f "setkfl/soid_k1_9m_v3_k${k}.npz" ]; then
    echo "=== [$(date +%H:%M:%S)] BUILD soid_k1_9m_v3_k${k} ==="
    $PY -u oppfeat_ens_v2.py --runs "$RUNS" --keep "$kv" \
      --csls_alpha 0.30 --rematch_th 0.48 --winlead setkfl/winlead_k8.npz \
      --out "setkfl/soid_k1_9m_v3_k${k}.tmp.npz"
    mv "setkfl/soid_k1_9m_v3_k${k}.tmp.npz" "setkfl/soid_k1_9m_v3_k${k}.npz"
  fi
done

cd ~/side_projects/aicup-go-task2/setkfl
BASE="runs/e169_k1_9m_v5"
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
  local tag="$1"; local emb="$2"; local dss="$3"; shift 3
  local extra="$*"
  [ -f "$BASE/DONE_$tag" ] && { echo "SKIP $tag"; return 0; }
  mkdir -p "$BASE/$tag"
  local jobs=()
  for ds in $dss; do
    stem="${ds%.npz}"
    for s in 0 1 2 3 4 5 6 7 8 9; do
      out="$BASE/$tag/${stem}_s${s}"
      [ -f "$out/pred.npz" ] && continue
      jobs+=("$ds $out $s")
    done
  done
  printf '%s\n' "${jobs[@]}" | xargs -r -n 3 -P 2 bash -c '
    ds="$1"; out="$2"; s="$3"
    ~/venvs/gtzan/bin/python -u ../setmodel.py --data "$ds" --emb "'"$emb"'" \
      --stream split --epochs 12 --steps 200 --layers 0 --d 256 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256 \
      --seed "$s" --out "$out" '"$extra"' > "${out}.log" 2>&1
  ' _
  agg_group "$tag"
  touch "$BASE/DONE_$tag"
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
  printf '%s\n' "${jobs[@]}" | xargs -r -n 4 -P 2 bash -c '
    ds="$1"; out="$2"; f="$3"; s="$4"
    ~/venvs/gtzan/bin/python -u ../setmodel.py --data "$ds" --emb "'"$emb"'" \
      --aug valaug.npz --aug_fold "$f" --allow_aug_oid \
      --stream split --epochs 12 --steps 220 --layers 0 --d 256 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256 \
      --seed "$((f * 10 + s))" --out "$out" '"$extra"' > "${out}.log" 2>&1
  ' _
  agg_aug5f "$tag"
  touch "$BASE/DONE_$tag"
}

OID_MIX="--oid soid_k1_9m_v3_k100.npz,soid_k1_9m_v3_k75.npz,soid_k1_9m_v3_k50.npz"

echo "=== [$(date +%H:%M:%S)] E-169 START ==="
run_std k1_9m_v5_newpol_pairmix_d256 "set_embT.npz" "set_pfkfoxa.npz set_pfkflBa.npz set_pfkfxma.npz set_pfkfxa.npz" "$OID_MIX --oid_stream paired --oid_pool att"
run_std k1_9m_v5_newpol_attmix_d256  "set_embT.npz" "set_pfkfoxa.npz set_pfkflBa.npz set_pfkfxma.npz set_pfkfxa.npz" "$OID_MIX --oid_stream opp --oid_pool att"
run_aug5f k1_9m_v5_aug5f_pairmix_d256 "set_embT.npz" "set_pfkfoxa.npz set_pfkflBa.npz" "$OID_MIX --oid_stream paired --oid_pool att"
run_std k1_9m_v5_classic_pairmix_d256 "set_emb.npz" "set_pfkfla.npz set_pfkfxa.npz set_pfkfxza.npz" "$OID_MIX --oid_stream paired --oid_pool att"
echo "=== [$(date +%H:%M:%S)] E-169 ALL_DONE ==="
