#!/bin/bash
# usage: watchdog.sh <epoch second> <driver pid> [...]. At that time, stop the listed driver scripts, their evaluator children and
# those children's vLLM server process groups. Everything by pid; no pattern matching.
cd /workspace; T=$1; shift
while [ $(date +%s) -lt $T ]; do sleep 5; done
for P in "$@"; do
  kill -0 $P 2>/dev/null || continue
  EV=$(pgrep -P $P)
  kill -TERM $P 2>/dev/null
  for E in $EV; do
    SV=$(pgrep -P $E)
    kill -TERM $E 2>/dev/null
    for S in $SV; do kill -TERM -- -$S 2>/dev/null; done
    sleep 5
    for S in $SV; do kill -KILL -- -$S 2>/dev/null; done
    kill -KILL $E 2>/dev/null
    echo "[$(date -u +%H:%M:%S)] watchdog stopped driver $P evaluator $E servers $SV" >> logs/watchdog.log
  done
done
echo "[$(date -u +%H:%M:%S)] watchdog done" >> logs/watchdog.log
