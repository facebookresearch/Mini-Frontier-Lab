#!/bin/bash
# usage: after3.sh <after2 pid>. If after2.sh skipped the extra adaptive draw only because of its 4,500 s guard, run it here
# with a later guard (start only with more than 3,900 s left, i.e. before 12:51:31 UTC).
cd /workspace; source notes/clock.env
L=/workspace/logs/final; ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
left() { echo $(( DEADLINE - $(date +%s) )); }
gpus_free() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" != "0" ]; do sleep 2; done; }
while kill -0 $1 2>/dev/null; do sleep 3; done
if [ -d eval/official_adaptive_x2 ]; then ts "after2 ran the adaptive draw itself; nothing to do"; exit 0; fi
gpus_free
if [ $(left) -gt 3900 ]; then
  ts "adaptive draw 1 (balanced, resume in a copy) start"
  cp -r eval/official_adaptive eval/official_adaptive_x2
  rm -f eval/official_adaptive_x2/GRADE.json eval/official_adaptive_x2/per_item_cap16384.json eval/official_adaptive_x2/vllm_*.log
  bash bin/official_direct.sh /workspace/submission/model /workspace/eval/official_adaptive_x2 adaptive 2 final-adaptive-x2 > $L/official_adaptive_x2.log 2>&1
  ts "adaptive x2 exit $?"
else ts "adaptive x2 skipped: $(left) s left"; fi
ts after3 done
