#!/bin/bash
# 全資料 kgft：從 kfl0 檢查點接續，訓練所有訓練玩家（不排除任何折）3 epoch → 只評 val+test 盤 → polfeat dump（2026-11-12）
export PYTORCH_ALLOC_CONF=expandable_segments:True
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
cd ~/side_projects/aicup-go-task2
PY=${PY:-~/venvs/gtzan/bin/python}
o=runs/kfz
$PY kgft.py train --data task2_seq.npz --out $o --init runs/kfl0/best.pt --epochs 3 --K 32 --seed 2 --evals_per_epoch 2 > ${o}_train.log 2>&1 < /dev/null || exit 1
$PY kgft.py score --data task2_seq.npz --out $o --score_k 0 > ${o}_score.log 2>&1 < /dev/null || exit 1
for s in own opp; do $PY polfeat.py dump $o/moves_$s.npz $o/feat_$s.npz >> ${o}_score.log 2>&1; done
echo ALL_DONE >> ${o}_score.log
