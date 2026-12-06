#!/usr/bin/env bash
# After the learner has exited: three more pool engines on GPUs 5-7 (same settings as the five training engines).
source /app/work/tools/env.sh
export VLLM_TUNED_CONFIG_FOLDER=/app/work/recipe/moe-configs
cd /app/work
for g in "${@:-5 6 7}"; do
  for gg in $g; do
    setsid nohup bash recipe/sampler.sh /app/work/pool $gg p$gg --tp 1 --model /app/work/fp8-experts --max-num-seqs 512 \
      --gpu-memory-utilization 0.92 --batch-rng --seed $((740+gg*17)) --max-model-len 24576 > pool/logs/sampler-p$gg.log 2>&1 &
    sleep 3
  done
done
