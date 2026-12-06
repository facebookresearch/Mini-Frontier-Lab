#!/bin/bash
# usage: kill_run.sh <tag>   -- kill every process whose command line mentions /workspace/runs/<tag>/ or the launcher for it
T=$1
for s in TERM KILL; do
  for pid in $(pgrep -f "/workspace/runs/$T( |/|$)"); do [ "$pid" != "$$" ] && kill -$s $pid 2>/dev/null; done
  sleep 3
done
pgrep -f "/workspace/runs/$T( |/|$)" | wc -l
