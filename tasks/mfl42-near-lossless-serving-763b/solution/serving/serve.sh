#!/usr/bin/env bash
# SM90, one vLLM 0.33.0 replica, all eight GPUs. No preparation is required.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export MODEL_DIR="${MODEL_DIR:-/model-cache/dsv41-flash-1017}"
export SCRATCH_DIR="${SCRATCH_DIR:-/tmp/dsv41-$(id -u)}"
port=${PORT:-8000}
bind=${HOST:-0.0.0.0}
model=deepseek-ai/DeepSeek-V4.1-Flash-1017
export HOME="$SCRATCH_DIR/home" VLLM_CACHE_ROOT="$SCRATCH_DIR/vllm-cache"
export XDG_CACHE_HOME="$SCRATCH_DIR/xdg-cache" TRITON_CACHE_DIR="$SCRATCH_DIR/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH_DIR/inductor-cache" CUDA_CACHE_PATH="$SCRATCH_DIR/cuda"
export TORCH_EXTENSIONS_DIR="$SCRATCH_DIR/torch-extensions" FLASHINFER_WORKSPACE_BASE="$SCRATCH_DIR/flashinfer"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$FLASHINFER_WORKSPACE_BASE"
mem=$(nvidia-smi --id=0 --query-gpu=memory.total --format=csv,noheader,nounits)
sizes="1,2,4,6,12,18,$(seq -s, 8 8 248),$(seq -s, 256 16 512),576,640,704,768,896,1024"
replay=128,256,384,512,768,1024
extra=()
if (( mem >= 120000 ));then
    profile=h200
    maxlen=1048576
    seqs=512
    export DSV41_PREFILL_DRAFTS=-1 VLLM_HUMMING_MOE_GEMM_TYPE=indexed
    spec='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","enable_adaptive_verification":true,"rejection_sample_method":"standard"}'
    sizes+=",1152,1280,1536,1792,2048,2304,2560,2816,3072,3584,4096"
    replay+=",1536,2048,3072,4096"
    extra+=(--gpu-memory-utilization 0.84 --enable-batch-sharded-sampling --engram-config '{"cpu_offload":false}')
else
    profile=h100
    maxlen=1048576
    seqs=256
    export DSV41_PREFILL_DRAFTS=2 VLLM_HUMMING_MOE_GEMM_TYPE=indexed
    spec='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","enable_adaptive_verification":true,"rejection_sample_method":"standard"}'
    extra+=(--gpu-memory-utilization 0.83 --enable-batch-sharded-sampling --engram-config '{"cpu_offload":true}')
fi
# Begin prepared kernel cache
if [[ -n "${PREPARED_DIR:-}" && -f "$PREPARED_DIR/$profile/complete" ]]; then
    python3 -B "$here/seed_cache.py" "$PREPARED_DIR/$profile" "$SCRATCH_DIR"
fi
# End prepared kernel cache
export PYTHONPATH="$here/profiles/$profile:$here/python"
export DSV41_OVERLAY_DIR="$SCRATCH_DIR/source-$profile"
export DSV41_WARMUP_FLAG="$SCRATCH_DIR/warmup-$port.pending"
exec python3 "$here/python/launch.py" "$port" "$bind" "$model" \
    vllm serve "$MODEL_DIR" --served-model-name "$model" --host "$bind" --port "$port" \
    --tensor-parallel-size 8 --enable-expert-parallel --language-model-only \
    --tokenizer-mode deepseek_v41 --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 --load-format instanttensor --max-model-len "$maxlen" \
    --max-num-batched-tokens 16384 --max-num-seqs "$seqs" --speculative-config "$spec" \
    --compilation-config "{\"cudagraph_capture_sizes\":[$sizes],\"decoder_replay_cudagraph_capture_sizes\":[$replay]}" \
    --attention-config '{"indexer_tp_shard_min_rows":512}' --scheduler-cls dsv41_sched.DSV41Scheduler \
    --disable-uvicorn-access-log --middleware warmup_gate.WarmupGate "${extra[@]}"
