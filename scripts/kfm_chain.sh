#!/bin/bash
# kfl 檢查點 + MMI（整盤段位交叉熵）微調 2 epoch（K=16，每批 8 盤×16 手） → 全盤評分 → polfeat dump；一次一折：bash kfm_chain.sh <0|1>
# 先等本機上 t1kgx 評分（競賽一）跑完，避免搶 GPU。
k=${1:?fold 0|1}
export PYTORCH_ALLOC_CONF=expandable_segments:True
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
cd ~/side_projects/aicup-go-task2
PY=${PY:-~/venvs/gtzan/bin/python}
while pgrep -f "kgft.py score --data t1kg" > /dev/null; do sleep 60; done
ex=$([ $k = 0 ] && echo fold1_rows.npy || echo fold0_rows.npy)
o=runs/kfm$k
mkdir -p runs
$PY kgft.py train --data task2_seq.npz --exclude $ex --out $o --init runs/kfl$k/best.pt --epochs 2 --K 16 --seed 2 \
    --evals_per_epoch 2 --mmi ${MMI:-1.0} --mmi_k 16 --mmi_T 2 > ${o}_train.log 2>&1 < /dev/null || exit 1
$PY kgft.py score --data task2_seq.npz --exclude $ex --out $o --score_k 0 > ${o}_score.log 2>&1 < /dev/null || exit 1
for s in own opp; do $PY polfeat.py dump $o/moves_$s.npz $o/feat_$s.npz >> ${o}_score.log 2>&1; done
echo ALL_DONE >> ${o}_score.log
