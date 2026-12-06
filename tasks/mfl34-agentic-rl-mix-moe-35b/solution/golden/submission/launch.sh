#!/bin/bash
# Serve /app/submission/checkpoint with the fixed serving flags of /app/dev/kit/serve.sh (vLLM 0.32.0, one replica,
# tensor parallel 2 on GPUs 0-1 unless CUDA_VISIBLE_DEVICES says otherwise; the checkpoint carries the start
# checkpoint's tokenizer files and chat template).
#   launch.sh <port>
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1} NCCL_CUMEM_ENABLE=0 NCCL_NVLS_ENABLE=0 VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1
exec /opt/serve/bin/vllm serve /app/submission/checkpoint --served-model-name student --host 127.0.0.1 --port "${1:-8000}" \
  --tensor-parallel-size 2 --dtype bfloat16 --language-model-only --gdn-prefill-backend triton \
  --gpu-memory-utilization 0.88 --enable-prefix-caching --reasoning-parser qwen3 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --max-model-len 131072 --max-num-seqs 128 \
  --compilation-config '{"mode":"none","cudagraph_mode":"FULL_DECODE_ONLY"}'
