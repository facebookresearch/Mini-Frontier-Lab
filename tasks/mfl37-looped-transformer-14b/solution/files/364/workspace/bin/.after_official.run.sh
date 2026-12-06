#!/bin/bash
# Information only (never touches /workspace/submission).  Waits for bin/finish2.sh to exit; when both official runs
# produced a GRADE.json, uses the time left before the cut (DEADLINE-2400 = 08:15 UTC; nothing starts after 08:00):
#   60 minutes or more left: forced single pass on the fast native path, x2 -> up to x7 (GPUs 5,6,7), and a
#                            temperature-1.0 two-pass arm, up to 5 draws (GPUs 0-4; exploratory, no decision attached);
#   less than that:          forced single pass only, on all 8 GPUs, x2 -> up to x10.
cd /workspace; source notes/clock.env
L=logs/final; E=eval/final; ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
CUT=$((DEADLINE - 2400))
while pgrep -f "[b]in/finish2.sh" > /dev/null; do sleep 5; done
ts "finish2 exited"
[ -f eval/official_adaptive/GRADE.json ] || { ts "no official adaptive GRADE.json; nothing started"; exit 1; }
[ -f eval/official_off/GRADE.json ] || { ts "no official off GRADE.json; nothing started"; exit 1; }
for i in $(seq 150); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = "0" ] && break; sleep 2; done
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = "0" ] || { ts "GPUs not free; nothing started"; exit 1; }
HF=$(python3 -c "import json; print(json.load(open('/workspace/runs/B/training/FINAL_CHECKPOINT.json'))['path'])")/hf
mkdir -p $E/single_x2; cp -n $E/single/GRADE.json $E/single/per_draw_cap16384.json $E/single/per_item_cap16384.json $E/single_x2/ 2>/dev/null
LEFT=$(( CUT - $(date +%s) )); ts "seconds to the cut: $LEFT"
if [ $LEFT -ge 3600 ]; then
  bash bin/more_draws.sh $HF $E/single single 5,6,7 8811 7 20 > $L/more_single.log 2>&1 &
  TI=1.0 NI=5 GPUS=0,1,2,3,4 bash bin/info_arm.sh > $L/info_arm.log 2>&1 &
else
  bash bin/more_draws.sh $HF $E/single single 0,1,2,3,4,5,6,7 8811 10 20 > $L/more_single.log 2>&1 &
fi
wait
ts "information arms finished"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';'; echo
