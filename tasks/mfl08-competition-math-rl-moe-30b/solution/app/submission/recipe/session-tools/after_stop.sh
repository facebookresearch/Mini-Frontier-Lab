#!/usr/bin/env bash
# after_stop.sh R: once the learner has exited (all replicas finished round R): stop the snapshot-prune loop, start the
# three extra panel engines on the learner's GPUs, build the grid from the round-R snapshots and queue stage 1, then
# wait for stage 1 and queue stage 2 (runbook steps 1-4, run unattended so that no time is lost between them).
cd /app/work; source tools/env.sh
R=$1; PRUNE_PID=$2
log=logs/after-stop.log
while pgrep -f "recipe/trainer_pool[.]py" > /dev/null; do sleep 2; done
echo "$(date -u +%T) learner exited" >> $log
for r in a b c; do
  f=$(printf "run-%s/states/actor-%04d.safetensors" $r $R)
  [[ -f $f ]] || { echo "$(date -u +%T) missing $f: stopping here" >> $log; exit 1; }
done
kill "$PRUNE_PID" 2>/dev/null
rm -f pool/queue/rl-*.json
bash tools/final_engines.sh 5 6 7
echo "$(date -u +%T) engines on GPUs 5-7 starting" >> $log
python3 tools/final.py stage1 f a:$R b:$R c:$R --grid 1,1.25,1.38,1.5,1.62 >> $log 2>&1 || { echo "$(date -u +%T) stage1 FAILED" >> $log; exit 1; }
echo "$(date -u +%T) stage 1 queued" >> $log
bash tools/auto_stage2.sh $R
echo "$(date -u +%T) stage 2 queued" >> $log
