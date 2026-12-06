#!/bin/bash
# Rolling fallback: each time the run writes an epoch checkpoint that is NOT the final one, export it with the starter,
# check it and install it as /workspace/submission/model. Stops when FINAL_CHECKPOINT.json appears (endgame.sh takes over).
# usage: fb_watch.sh [RUN=/workspace/runs/B] [FINAL_EPOCH=5]
cd /workspace; source notes/clock.env
RUN=${1:-/workspace/runs/B}; FINAL_EPOCH=${2:-5}
LOCK=/workspace/.staging/install.lock; mkdir -p /workspace/.staging /workspace/exports /workspace/logs/fb
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
DONE=""
while [ ! -f $RUN/training/FINAL_CHECKPOINT.json ] || [ -n "$FB_TEST" ]; do
  if [ -f $RUN/training/LATEST_CHECKPOINT.json ]; then
    CK=$(python3 -c "import json; print(json.load(open('$RUN/training/LATEST_CHECKPOINT.json'))['path'])")
    EP=$(python3 -c "import json; print(json.load(open('$CK/CHECKPOINT.json'))['progress']['cursor']['epoch'])")
    if [ "$CK" != "$DONE" ] && [ "$EP" -lt "$FINAL_EPOCH" ]; then
      DONE=$CK; N=$(basename $CK); EXP=/workspace/exports/fb_$N
      ts "exporting $CK (epoch $EP)"
      rm -rf $EXP
      python3 /opt/looped-qwen/starter.py export --run $RUN --checkpoint $CK --output $EXP --deadline $DEADLINE > logs/fb/export_$N.log 2>&1
      if python3 scripts/check_submission.py $EXP > logs/fb/check_$N.log 2>&1; then
        flock $LOCK bash -c "if [ -f $RUN/training/FINAL_CHECKPOINT.json ] && [ -z \"$FB_TEST\" ]; then echo 'final exists - not installing'; else bash scripts/install_submission.sh $EXP; fi" > logs/fb/install_$N.log 2>&1
        ts "epoch $EP: $(tail -1 logs/fb/install_$N.log)"
        rm -rf $EXP
      else
        ts "check failed for $N"; tail -2 logs/fb/check_$N.log
      fi
    fi
  fi
  [ -n "$FB_TEST" ] && break
  sleep 30
done
ts watcher done
