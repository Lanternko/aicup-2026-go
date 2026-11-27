#!/bin/bash
# E-149b: Overnight gpu5090 job — add trall_own_0..7 for 7,903-class oppid_f + build own soft-rank features
# + train f_attmixopp, f_tf1_75opp, and f_att75_oppown (opp + own combined!). Resumable (--pause checkpoint).
export PYTORCH_ALLOC_CONF=expandable_segments:True NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=4
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
L=runs/oppidf_own.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"

# 1. Build k50 for oppid_f opp (for mixed training)
[ -e setkfl/oid2f_k50.npz ] || {
  say "oppfeat f k50 start"
  $PY oppfeat.py --run runs/oppid_f --keep 0.5 --soft --out setkfl/oid2f_k50_tmp.npz >> $L 2>&1 < /dev/null \
    && mv setkfl/oid2f_k50_tmp.npz setkfl/oid2f_k50.npz || { say "oppfeat f k50 failed"; exit 1; }
}

# 2. Predict trall_own_0..7 using oppid_f (one part at a time, resumable)
for j in 0 1 2 3 4 5 6 7; do
  [ -f runs/oppid_f/pred_trall_own_$j.npz ] && continue
  say "predict trall_own_$j start"
  $PY - >> $L 2>&1 < /dev/null <<PYEOF || { rc=$?; say "predict own $j rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
import os, time, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
import kgft as KG
from kgid import KGId

dev = "cuda"
out = Path("runs/oppid_f")
d = np.load("task2_seq.npz")
moves, group, black = d["moves"], d["group"], d["black"].astype(bool)
n_turns_all = (moves != KG.PAD).sum(1)
mrows = KG.meta_rows("../kgft/kg/python", dev)
model = KGId(KG.load_kg("../kgft/b18c384nbt-humanv0.ckpt", "../kgft/kg/python", "cpu"), freeze=8).to(dev).to(memory_format=torch.channels_last)
sd = torch.load(out / "best.pt", map_location=dev, weights_only=False)
model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd["model"].items()})
model.eval()
fwd = torch.compile(model)

@torch.no_grad()
def positions(built):
    arrs = [torch.from_numpy(np.ascontiguousarray(x.reshape(-1, *x.shape[2:]))).to(dev) for x in built]
    board, mv, prev, ko, tn = arrs
    zs = []
    for i in range(0, len(mv), 768):
        s = slice(i, i + 768); n = len(mv[s])
        sp, gl, me = KG.kg_inputs(board[s], prev[s], ko[s], tn[s], mrows); m = mv[s]
        if n < 768:
            p = 768 - n
            sp, gl, me = (torch.cat([t, t[:1].expand(p, *t.shape[1:])]) for t in (sp, gl, me))
            m = torch.cat([m, m[:1].expand(p)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zs.append(fwd(sp.contiguous(memory_format=torch.channels_last), gl, me, m)[:n].float())
    return torch.cat(zs)

g0 = np.flatnonzero(group == 0)
part = np.array_split(g0, 8)[$j]
t0 = time.time()
res = []
for g0i in range(0, len(part), 2000):
    r = part[g0i:g0i + 2000]
    sb = black[r]
    ok = n_turns_all[r] >= np.where(sb, 1, 2)
    z = positions(KG.kg_build(moves[r], np.where(ok, sb, True), 48, seed=7000 + 1000003 * $j + g0i, side="own"))
    z = F.normalize(z.view(len(r), 48, -1).mean(1), dim=-1)
    z[torch.from_numpy(~ok).to(dev)] = 0
    res.append(z.cpu())
e = torch.cat(res).numpy().astype(np.float16)
np.savez(out / "tmp_trall_own_$j.npz", rows=part, emb=e)
os.replace(out / "tmp_trall_own_$j.npz", out / "pred_trall_own_$j.npz")
print(f"trall_own_$j: {len(part)} rows, {time.time()-t0:.0f}s", flush=True)
PYEOF
  say "predict trall_own_$j done"
done

# 3. Build own soft-rank features + opp+own concat for oppid_f
for kk in 100:1.0 75:0.75; do k=${kk%%:*}; kv=${kk##*:}
  [ -e setkfl/oid2f_own_k$k.npz ] || {
    $PY oppfeat.py --run runs/oppid_f --keep $kv --soft --side own --out setkfl/oid2f_own_tmp.npz >> $L 2>&1 < /dev/null \
      && mv setkfl/oid2f_own_tmp.npz setkfl/oid2f_own_k$k.npz || { say "oppfeat f own k$k failed"; exit 1; }
  }
  [ -e setkfl/oid2f_oo_k$k.npz ] || {
    $PY - >> $L 2>&1 <<PYEOF && mv setkfl/oid2f_oo_tmp.npz setkfl/oid2f_oo_k$k.npz || { say "concat oo k$k failed"; exit 1; }
import numpy as np
a, b = np.load("setkfl/oid2f_k$k.npz"), np.load("setkfl/oid2f_own_k$k.npz")
np.savez("setkfl/oid2f_oo_tmp.npz", **{n: np.hstack([a[n], b[n]]) for n in a.files if n.endswith(("_E", "_E_f0", "_E_f1"))})
print("concat oo k$k", np.load("setkfl/oid2f_oo_tmp.npz")["tr_E"].shape, flush=True)
PYEOF
  }
done

# 4. Train f_attmixopp, f_tf1_75opp, f_att75_oo (2-way parallel)
cd setkfl
L=../runs/oppidf_own.log
B="--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256"
run_group() {
  local tag="$1"; shift
  local extra="$*"
  [ -f runs/oid/DONE_$tag ] && return 0
  mkdir -p runs/oid/$tag
  say "group $tag start"
  local cmds=()
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      local o=runs/oid/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      cmds+=("$PY setmodel.py --data set_$r.npz --out $o --seed $s $B --stream split --emb set_emb.npz $extra > $o.log 2>&1 < /dev/null")
    done
  done
  if [ ${#cmds[@]} -gt 0 ]; then
    printf '%s\n' "${cmds[@]}" | xargs -P 2 -I{} bash -c '{}' || { say "group $tag failed"; return 1; }
  fi
  local ok=$(grep -l "^done;" runs/oid/$tag/set_*.log 2>/dev/null | wc -l)
  if [ "$ok" -eq 30 ]; then
    touch runs/oid/DONE_$tag; say "done $tag (30/30)"
  else
    say "incomplete $tag ($ok/30)"; return 1
  fi
}

run_group f_attmixopp --oid oid2f_k100.npz,oid2f_k75.npz,oid2f_k50.npz --oid_eval oid2f_k75.npz,oid2f_k100.npz --oid_stream opp --oid_pool att || exit 1
run_group f_tf1_75opp --oid oid2f_k75.npz --oid_eval oid2f_k75.npz,oid2f_k100.npz --oid_stream opp --oid_pool tf1 || exit 1
run_group f_att75_oo --oid oid2f_oo_k75.npz --oid_eval oid2f_oo_k75.npz,oid2f_oo_k100.npz --oid_stream opp --oid_pool att || exit 1

say "ALL_DONE"
