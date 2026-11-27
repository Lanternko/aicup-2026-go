#!/bin/bash
# usage: bash launch_kfcs.sh <fold> [pid to wait for] [estimated minutes]
k=$1; wp=$2; est=${3:-1500}
cd ~/side_projects/aicup-go-task2
R=experiments/kgft/runtime/kfcs$k
mkdir -p $R
cat > $R/run.sh <<EOR
#!/bin/bash
# AI CUP Task 2 kfcs$k: score kfc$k (10-rank cond) on 50% training players + val/test, 96 stratified moves/game; then val/test full-game; polfeat dumps
# Job: ~/side_projects/aicup-go-task2/kfcs_chain.sh $k $wp; PIDS holds its pid, watch.sh writes DONE/FAILED.
EOR
cat > $R/watch.sh <<EOW
#!/bin/bash
cd "\$(dirname "\$0")"
pid=\$(cat PIDS)
while kill -0 "\$pid" 2>/dev/null; do sleep 60; done
if grep -q ALL_DONE ~/side_projects/aicup-go-task2/runs/kfc${k}_s96.log 2>/dev/null; then
  echo "\$(date -Iseconds) done: kfc$k s96 + full features written" >> orchestrate.log; touch DONE
else
  echo "\$(date -Iseconds) chain exited without ALL_DONE" >> orchestrate.log; touch FAILED
fi
EOW
echo "$(date -Iseconds) start kfcs$k stratified-96 + full val/test scoring ($est min)" >> $R/orchestrate.log
setsid nohup bash kfcs_chain.sh $k $wp > runs/kfcs${k}_chain.out 2>&1 < /dev/null &
echo $! > $R/PIDS
setsid nohup bash $R/watch.sh > /dev/null 2>&1 < /dev/null &
echo started kfcs$k pid $(cat $R/PIDS)
