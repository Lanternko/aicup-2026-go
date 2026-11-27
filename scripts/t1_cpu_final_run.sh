#!/bin/bash
set -e
cd ~/side_projects/aicup-go-t1eval
PY=~/venvs/aicup-t1/bin/python
export OMP_NUM_THREADS=4
LOG=logs/t1_cpu_final.log
> $LOG

T=runs/v3bdev/emb.npz,runs/v3bdev_s1/emb.npz,runs/v3bdev_own/emb.npz
F=runs/v3bf/emb.npz,runs/v3bf_s1/emb.npz,runs/v3bf_own/emb.npz

echo "=== 1. t1_23_emb3_p2o2o (v2_all4_fullft + separate emb3 fp_v2_avg3_fullft, n_avg=10) ===" >> $LOG
$PY -m task1.verify2 predict2 --out t1_23_emb3_p2o2o \
    --emb_train $T --emb $F \
    --emb2 runs/seqagg_v2_all4_fullft/emb.npz \
    --emb3 runs/seqagg_fp_v2_avg3_fullft/emb.npz \
    --kg --rel --n_avg 10 --jos --o2o_tau 0.5 --o2o_min_games 2 >> $LOG 2>&1

echo "=== 2. t1_23_m7e3_p2o2o (v2_mega7_fullft + separate emb3 fp_v2_avg3_fullft, n_avg=10) ===" >> $LOG
$PY -m task1.verify2 predict2 --out t1_23_m7e3_p2o2o \
    --emb_train $T --emb $F \
    --emb2 runs/seqagg_v2_mega7_fullft/emb.npz \
    --emb3 runs/seqagg_fp_v2_avg3_fullft/emb.npz \
    --kg --rel --n_avg 10 --jos --o2o_tau 0.5 --o2o_min_games 2 >> $LOG 2>&1

echo "=== 3. t1_24_cpu_blend_p2o2o (3-way blend of t1_22 + emb3 + m7e3 = 30 HGBs x 10 models x 2 backbones) ===" >> $LOG
$PY - <<'EOF' >> $LOG 2>&1
from pathlib import Path
import numpy as np
import pandas as pd
from task1 import evalkit as E, verify2 as T
from task1.onetoone import sink

s22 = np.load("data/results/task1v2_S_t1_22_dual_p2o2o.npz")
s23 = np.load("data/results/task1v2_S_t1_23_emb3_p2o2o.npz")
sm7 = np.load("data/results/task1v2_S_t1_23_m7e3_p2o2o.npz")

rows, dump = [], {}
for sp in ("public", "private"):
    f = T.test_fold2(sp)
    # Blend raw pre-o2o score matrices equally (all on identical HGB logit scale)
    S = (s22[sp].astype(np.float64) + s23[sp].astype(np.float64) + sm7[sp].astype(np.float64)) / 3.0
    dump[sp] = S
    m = f.sizes >= 2
    S_o2o = S.copy()
    S_o2o[m] = sink(S_o2o[m], 0.5, 0)
    changed = int((S_o2o[m].argmax(1) != S[m].argmax(1)).sum())
    dump[sp + "_o2o"] = S_o2o
    top = E.top5(S_o2o)
    print(sp, f"blend o2o (min_games=2, n={int(m.sum())}): changed {changed} top-1; distinct top-1 {len(set(top[:,0]))}/400")
    rows += [[q] + [f.cand_ids[i] for i in t] for q, t in zip(f.question_ids, top)]

np.savez("data/results/task1v2_S_t1_24_cpu_blend_p2o2o.npz", **dump)
sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
p = Path("data/submissions/half/t1_24_cpu_blend_p2o2o_new.csv")
sub.to_csv(p, index=False)
T.merge_upload(sub, Path("data/submissions/t1_24_cpu_blend_p2o2o.csv"))
EOF
echo "ALL DONE" >> $LOG
