#!/usr/bin/env bash
# keep snapshots that are multiples of 8 and the 12 most recent of each replica (a snapshot is 1.8 GB)
for run in /app/work/run-a /app/work/run-b /app/work/run-c; do
  last=$(ls "$run"/states/actor-*.safetensors 2>/dev/null | tail -n 1 | sed 's/.*actor-0*\([0-9]\+\)\.safetensors/\1/')
  [[ -n "$last" ]] || continue
  for f in "$run"/states/actor-*.safetensors; do
    n=$(basename "$f" | sed 's/actor-0*\([0-9]\+\)\.safetensors/\1/'); n=${n:-0}
    if (( n % 8 != 0 && n < last - 12 )); then rm -f "$f"; fi
  done
done
