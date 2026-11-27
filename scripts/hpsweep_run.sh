#!/bin/bash
# 集合模型超參數重掃（使用者 11-17「排進去，確保 GPU 不要空閒；沒事做就做 prio2，有事做就讓位」）。
#   gq 等級 5、--pause checkpoint：有別的工作就被 SIGTERM，重送同一個工作會跳過 log 有 done 的 run（最多損失 1 個 run 約 1 分鐘）。
#   基準 = ens30 的設定（run_set.sh：--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --stream split），
#   每組只改一兩個參數；每組 3 配方（pfkfla/pfkfxa/pfkfxza）× 10 seed，跟 ens30 一樣拼成 30 個成員做 valsim。
#   11-17 Fable 第十次：base（同環境基準）排第一；刪 L1（split 不讀 --layers）、wd0／wd05（幾乎沒作用）；
#   ep20 改 --steps 400（不多給 val 挑 epoch 的機會）；補 drop0.1、steps100、noise0.05／0.2 看劑量反應；順序照資訊量排，被讓位時先拿到最有用的組。
#   輸出 runs/hp/<組>/set_<配方>_s<seed>/pred.npz；做完一組寫 runs/hp/DONE_<組>。
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
cd ~/side_projects/aicup-go-task2/setkfl
PY=~/venvs/gtzan/bin/python
B="--epochs 10 --steps 200 --layers 0 --d 128 --drop 0.3 --lr 3e-4 --wd 0.01 --batch 256"
while read -r tag extra; do
  [ -z "$tag" ] && continue
  [ -f runs/hp/DONE_$tag ] && continue
  mkdir -p runs/hp/$tag
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for r in pfkfla pfkfxa pfkfxza; do
      o=runs/hp/$tag/set_${r}_s$s
      grep -q "^done;" $o.log 2>/dev/null && continue
      # 後面的參數覆蓋前面的（argparse 取最後一個）
      $PY setmodel.py --data set_$r.npz --out $o --seed $s $B $extra --stream split --emb set_emb.npz \
        > $o.log 2>&1 < /dev/null || { echo "FAIL $tag $r $s" >> runs/hp/sweep.log; exit 1; }
    done
  done
  touch runs/hp/DONE_$tag; echo "$(date +%F_%T) done $tag" >> runs/hp/sweep.log
done <<'CFG'
base
drop4 --drop 0.4
noise1 --noise 0.1
d256 --d 256
st400 --steps 400
drop5 --drop 0.5
noise2 --noise 0.2
drop2 --drop 0.2
noise05 --noise 0.05
d64 --d 64
d384 --d 384
d256drop4 --d 256 --drop 0.4
lr1e3 --lr 1e-3
lr1e4st400 --lr 1e-4 --steps 400
st100 --steps 100
drop1 --drop 0.1
b512 --batch 512
CFG
echo "$(date +%F_%T) ALL_DONE" >> runs/hp/sweep.log
