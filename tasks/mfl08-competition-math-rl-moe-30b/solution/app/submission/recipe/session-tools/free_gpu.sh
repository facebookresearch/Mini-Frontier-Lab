#!/usr/bin/env bash
# free_gpu.sh G [G ...]: stop the pool engine on GPU G for good (the supervisor is stopped first so that it does not
# restart the engine), hand a job the engine had claimed back to the queue, and show the memory of the GPUs.
cd /app/work
sups=()
for g in "$@"; do
  sup=$(pgrep -f "sampler.sh /app/work/pool $g p$g " | head -n 1)
  if [[ -z "$sup" ]]; then echo "no supervisor for GPU $g"; continue; fi
  eng=$(pgrep -P "$sup" -f rollout.py | head -n 1)
  kill -STOP "$sup"
  kill -TERM -- "-$sup"
  sups+=("$sup:$eng")
  echo "GPU $g: supervisor $sup engine $eng"
done
sleep 12
for x in "${sups[@]}"; do
  sup=${x%%:*}; eng=${x##*:}
  kill -KILL -- "-$sup" 2>/dev/null
  if [[ -n "$eng" ]]; then
    for claim in pool/queue/*.working-$eng; do
      [[ -e "$claim" ]] && mv -v "$claim" "${claim%.working-$eng}.json"
    done
  fi
done
sleep 6
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';'; echo
