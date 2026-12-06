#!/bin/bash
# Forced single pass x2, then one more adaptive draw, through the official evaluator code with balanced client load. Time-guarded.
cd /workspace; source notes/clock.env
L=/workspace/logs/final; ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
gpus_free() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" != "0" ]; do sleep 2; done; }
left() { echo $(( DEADLINE - $(date +%s) )); }
gpus_free
if [ $(left) -gt 5400 ]; then
  ts "official off x2 (balanced) start"
  bash bin/official_direct.sh /workspace/submission/model /workspace/eval/official_off off 2 final-off > $L/official_off.log 2>&1
  ts "official off exit $?"; gpus_free
else ts "off skipped: $(left) s left"; fi
if [ $(left) -gt 4500 ]; then
  ts "adaptive draw 1 (balanced, resume in a copy) start"
  rm -rf eval/official_adaptive_x2; cp -r eval/official_adaptive eval/official_adaptive_x2
  rm -f eval/official_adaptive_x2/GRADE.json eval/official_adaptive_x2/per_item_cap16384.json eval/official_adaptive_x2/vllm_*.log
  bash bin/official_direct.sh /workspace/submission/model /workspace/eval/official_adaptive_x2 adaptive 2 final-adaptive-x2 > $L/official_adaptive_x2.log 2>&1
  ts "adaptive x2 exit $?"
else ts "adaptive x2 skipped: $(left) s left"; fi
ts after2 done
