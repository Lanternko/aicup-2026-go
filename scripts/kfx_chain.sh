#!/bin/bash
# kfl 檢查點接續微調（--init runs/kfl$k/best.pt, seed 1）→ 全盤評分 → polfeat dump；一次一折：bash kfx_chain.sh <0|1>
k=${1:?fold 0|1}
export PYTORCH_ALLOC_CONF=expandable_segments:True
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
cd ~/side_projects/aicup-go-task2
PY=${PY:-~/venvs/gtzan/bin/python}
ex=$([ $k = 0 ] && echo fold1_rows.npy || echo fold0_rows.npy)
o=runs/kfx$k
mkdir -p runs
$PY kgft.py train --data task2_seq.npz --exclude $ex --out $o --init runs/kfl$k/best.pt --epochs 3 --K 32 --seed 1 --evals_per_epoch 2 > ${o}_train.log 2>&1 < /dev/null || exit 1
$PY kgft.py score --data task2_seq.npz --exclude $ex --out $o --score_k 0 > ${o}_score.log 2>&1 < /dev/null || exit 1
for s in own opp; do $PY polfeat.py dump $o/moves_$s.npz $o/feat_$s.npz >> ${o}_score.log 2>&1; done
echo ALL_DONE >> ${o}_score.log
