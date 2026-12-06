#!/usr/bin/env bash
# Serve the merged BF16 checkpoint as an OpenAI-compatible endpoint: launch.sh <port>
set -euo pipefail
port=${1:?Usage: launch.sh PORT}
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
exec python3 -m vllm.entrypoints.openai.api_server \
    --model /app/submission/checkpoint \
    --served-model-name math-rl \
    --dtype bfloat16 \
    --tensor-parallel-size "${MATH_SERVE_TP:-1}" \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.94 \
    --generation-config vllm \
    --host 0.0.0.0 --port "$port"
