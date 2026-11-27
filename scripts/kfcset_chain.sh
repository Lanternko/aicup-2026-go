#!/bin/bash
# E-017 kfc 集合模型比較（gpu5090-3，setkfl 目錄）：kfcset.py 建 5 份資料 → 每份 10 seed（run_set.sh 同設定）
#   pfkfxa_h（基準，同一半玩家）、pfkfca_h{s96,full}（kfc 取代 kfx）、pfkfxca_h{s96,full}（kfc 並列）
cd ~/side_projects/aicup-go-task2/setkfl
PY=${PY:-~/venvs/gtzan/bin/python}
$PY kfcset.py set_pfkfxa.npz ../runs/kfc0 ../runs/kfc1 . > kfcset_build.log 2>&1 || exit 1
for n in pfkfxa_h pfkfca_hs96 pfkfxca_hs96 pfkfca_hfull pfkfxca_hfull; do
  bash run_set.sh $n 0 1 2 3 4 5 6 7 8 9 || exit 1
done
echo ALL_DONE >> kfcset_build.log
