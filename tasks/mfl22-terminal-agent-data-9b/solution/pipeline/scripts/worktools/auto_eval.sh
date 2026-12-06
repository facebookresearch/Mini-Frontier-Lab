#!/bin/bash
# Work tool: start the side-by-side evaluations as soon as both remaining fine-tunes have exported.
cd /app/work
while :; do
  ok=1
  for n in A C; do
    [ -f exp/$n/FAILED ] && { echo "$(date -u +%H:%M:%S) $n FAILED"; }
    [ -f exp/$n/train_done ] || [ -f exp/$n/FAILED ] || ok=0
  done
  [ $ok = 1 ] && break
  sleep 15
done
# wait for the GPUs to be released
for _ in $(seq 1 60); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)
  [ "$busy" = 0 ] && break
  sleep 5
done
echo "$(date -u +%H:%M:%S) starting evaluations"
/app/work/bin/eval_round1.sh "1 2 3 4 5 6" 40 "7 8 9 10 11 12" 1630
