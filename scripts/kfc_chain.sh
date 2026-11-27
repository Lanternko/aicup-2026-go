#!/bin/bash
# kfc：kfl 檢查點 + (side, rank) 嵌入加在主幹輸入（--cond，零初始化）接續 3 epoch → NLL 門檻 → 評分（每盤 48 手 × 10 段位）→ polfeat dump
# 一次一折：bash kfc_chain.sh <0|1>。kfl0 在 gpu5090-3、kfl1 在 gpu5090。
# 門檻：最後一次 eval 的本方 NLL 要比 step 0（＝kfl 本身，同一批 eval 局面）低至少 GATE（預設 0.010）。
# kfx（同配方續訓、沒有嵌入）只降 0.0045，沒贏過它就不花 ~11 小時評分。
k=${1:?fold 0|1}
export PYTORCH_ALLOC_CONF=expandable_segments:True
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
cd ~/side_projects/aicup-go-task2
PY=${PY:-~/venvs/gtzan/bin/python}
ex=$([ $k = 0 ] && echo fold1_rows.npy || echo fold0_rows.npy)
o=runs/kfc$k
mkdir -p runs
$PY kgft.py train --data task2_seq.npz --exclude $ex --out $o --init runs/kfl$k/best.pt --cond --epochs 3 --K 32 --seed 3 \
    --evals_per_epoch 1 --eval_games 1000 > ${o}_train.log 2>&1 < /dev/null || exit 1
$PY - ${o}_train.log ${GATE:-0.010} <<'EOF' >> ${o}_train.log 2>&1 || { echo GATE_FAIL >> ${o}_train.log; exit 0; }
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
d_own = recs[0]["own"]["nll"] - recs[-1]["own"]["nll"]
d_opp = recs[0]["opp"]["nll"] - recs[-1]["opp"]["nll"]
print(f"GATE own nll drop {d_own:.4f}, opp {d_opp:.4f} (need own >= {sys.argv[2]})")
sys.exit(0 if d_own >= float(sys.argv[2]) else 1)
EOF
echo GATE_PASS >> ${o}_train.log
$PY kgft.py score --data task2_seq.npz --exclude $ex --out $o --cond --score_k ${SCORE_K:-48} > ${o}_score.log 2>&1 < /dev/null || exit 1
for s in own opp; do $PY polfeat.py dump $o/moves_$s.npz $o/feat_$s.npz >> ${o}_score.log 2>&1; done
echo ALL_DONE >> ${o}_score.log
