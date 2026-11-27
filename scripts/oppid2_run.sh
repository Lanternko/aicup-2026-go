#!/bin/bash
# E-143 對手辨識召回率：(1) 閘門版 g 推論改取 96 個局面（原 48）；(2) 從 g 接著再訓 3 epoch（lr 減半、類別矩陣沿用）→ g2。
# 只輸出 ho 與 valq_opp（量封閉集 top-1 與驗證模擬），g2 另出 test_opp。可接續：train 收 SIGTERM 存檔、predict 跳過已寫好的檔。
export PYTORCH_ALLOC_CONF=expandable_segments:True
[ -x $HOME/.local/bin/zigcc ] && export CC=$HOME/.local/bin/zigcc
cd ~/side_projects/aicup-go-task2
PY=~/venvs/gtzan/bin/python
B="--data task2_seq.npz --players task2_player.npy --no_val"
L=runs/oppid2.log
say() { echo "$(date -Iseconds) $*" >> $L; }
say "start on $(hostname)"
mkdir -p runs/oppid_gk96
[ -e runs/oppid_gk96/best.pt ] || ln -s ../oppid_g/best.pt runs/oppid_gk96/best.pt
$PY oppid.py predict $B --out runs/oppid_gk96 --embed_k 96 --sets ho,valq_opp >> $L 2>&1 < /dev/null || { rc=$?; say "k96 predict rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
if [ ! -e runs/oppid_g2/train_done.json ]; then
  $PY oppid.py train $B --out runs/oppid_g2 --init runs/oppid_g/best.pt --init_head --epochs 3 --lr 1.5e-5 --head_lr 5e-4 >> $L 2>&1 < /dev/null
  if tail -2 $L | grep -q "rerun the same command"; then say "train paused, resumable"; exit 0; fi
  [ -e runs/oppid_g2/train_done.json ] || { say "train failed"; exit 1; }
fi
$PY oppid.py predict $B --out runs/oppid_g2 --sets ho,valq_opp,test_opp >> $L 2>&1 < /dev/null || { rc=$?; say "g2 predict rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
mkdir -p runs/oppid_g2k96
[ -e runs/oppid_g2k96/best.pt ] || ln -s ../oppid_g2/best.pt runs/oppid_g2k96/best.pt
$PY oppid.py predict $B --out runs/oppid_g2k96 --embed_k 96 --sets ho,valq_opp >> $L 2>&1 < /dev/null || { rc=$?; say "g2k96 predict rc=$rc"; [ $rc = 143 ] && exit 0; exit 1; }
say "ALL_DONE"
