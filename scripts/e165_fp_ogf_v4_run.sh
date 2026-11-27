#!/bin/bash
# E-165 (gpu5090): SplitNet v4 on independent trunks `kgid_foxpol` (fp) and `oppid_g` (ogf)
# using `polfeat_v2_kfab.npz` (125 non-redundant move features from kfa0/1 + kflB0/1 — independent of gpu5090-3's kfl!)
# Builds both zero-drift `noH` (214 cols) and full `full` (248 cols) and trains 4x d=256 pairmix groups (120 models)!
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/e165_fp_ogf_v4.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

for trunk in fp ogf; do
  for k in 100 75 50; do
    [ -f setkfl/soid_${trunk}_v4_full_k$k.npz ] || {
      say "build ${trunk} v4_noH & v4_full k$k"
      $PY - >> $L 2>&1 <<PYEOF || { say "build ${trunk} k$k failed"; exit 1; }
import numpy as np
v3 = np.load("setkfl/soid_${trunk}_v3_k$k.npz")
pf = np.load("setkfl/polfeat_v2_kfab.npz")
# In fp/ogf v3 (123 cols = no seqrank20):
#   0..59: orig 60, 60..81: H_shift/H_hd/e_nbr/e_nbr_hd (DROP in noH), 82,83,85: r1_adj/sr_adj/hd_dir (KEEP),
#   86..96: H_win/e_nbr_win (DROP in noH), 97..122: winlead_k8 (KEEP)
keep_noH = list(range(60)) + [82, 83, 85] + list(range(97, 123))
out_noH = {n: v3[n] for n in v3.files if not n.endswith(("_E", "_E_f0", "_E_f1"))}
out_full = dict(out_noH)
for n in ("tr_E", "val_E_f0", "val_E_f1", "te_E_f0", "te_E_f1"):
    out_noH[n]  = np.hstack([v3[n][:, keep_noH], pf[n]]).astype(np.float16)
    out_full[n] = np.hstack([v3[n],              pf[n]]).astype(np.float16)
np.savez("setkfl/soid_${trunk}_v4_noH_tmp.npz", **out_noH)
np.savez("setkfl/soid_${trunk}_v4_full_tmp.npz", **out_full)
print("built ${trunk} k$k noH:", out_noH["tr_E"].shape, "full:", out_full["tr_E"].shape, flush=True)
PYEOF
      mv setkfl/soid_${trunk}_v4_noH_tmp.npz setkfl/soid_${trunk}_v4_noH_k$k.npz
      mv setkfl/soid_${trunk}_v4_full_tmp.npz setkfl/soid_${trunk}_v4_full_k$k.npz
    }
  done
done

cd setkfl
L=../runs/e165_fp_ogf_v4.log
run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/e165_fp_ogf_v4/DONE_$tag ] && return 0
  mkdir -p runs/e165_fp_ogf_v4/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/e165_fp_ogf_v4/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s --layers 0 --drop 0.3 --wd 0.01 --batch 256 --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/e165_fp_ogf_v4/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/e165_fp_ogf_v4/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group fp_v4_noH_pairmix_d256  --epochs 15 --steps 400 --d 256 --lr 3e-4 --oid soid_fp_v4_noH_k100.npz,soid_fp_v4_noH_k75.npz,soid_fp_v4_noH_k50.npz --oid_eval soid_fp_v4_noH_k100.npz,soid_fp_v4_noH_k75.npz,soid_fp_v4_noH_k50.npz --oid_stream paired --oid_pool att || exit 1
run_group fp_v4_full_pairmix_d256 --epochs 15 --steps 400 --d 256 --lr 3e-4 --oid soid_fp_v4_full_k100.npz,soid_fp_v4_full_k75.npz,soid_fp_v4_full_k50.npz --oid_eval soid_fp_v4_full_k100.npz,soid_fp_v4_full_k75.npz,soid_fp_v4_full_k50.npz --oid_stream paired --oid_pool att || exit 1
run_group ogf_v4_noH_pairmix_d256 --epochs 15 --steps 400 --d 256 --lr 3e-4 --oid soid_ogf_v4_noH_k100.npz,soid_ogf_v4_noH_k75.npz,soid_ogf_v4_noH_k50.npz --oid_eval soid_ogf_v4_noH_k100.npz,soid_ogf_v4_noH_k75.npz,soid_ogf_v4_noH_k50.npz --oid_stream paired --oid_pool att || exit 1
run_group ogf_v4_full_pairmix_d256 --epochs 15 --steps 400 --d 256 --lr 3e-4 --oid soid_ogf_v4_full_k100.npz,soid_ogf_v4_full_k75.npz,soid_ogf_v4_full_k50.npz --oid_eval soid_ogf_v4_full_k100.npz,soid_ogf_v4_full_k75.npz,soid_ogf_v4_full_k50.npz --oid_stream paired --oid_pool att || exit 1

say "ALL_DONE"
