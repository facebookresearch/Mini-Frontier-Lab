#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1017 on the whole node (tensor parallel 8, expert parallel MoE), vLLM 0.33.0.
# See /app/submission/README.md for what changed and why. Same API, tokenizer mode, parsers and defaults as the
# current service. Environment: MODEL_DIR (checkpoint), PORT (default 8000), SCRATCH_DIR (writable; caches go there).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${MODEL_DIR:-/model-cache/dsv41-flash-1017}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
SCRATCH_DIR="${SCRATCH_DIR:-/app/work/scratch}"
SERVED_NAME="deepseek-ai/DeepSeek-V4.1-Flash-1017"
mkdir -p "$SCRATCH_DIR"

# Everything the engine writes stays under SCRATCH_DIR (the home directory may not be writable).
export HOME="$SCRATCH_DIR/home"
export VLLM_CACHE_ROOT="$SCRATCH_DIR/vllm-cache"
export TRITON_CACHE_DIR="$SCRATCH_DIR/triton-cache"
export FLASHINFER_WORKSPACE_BASE="$SCRATCH_DIR/flashinfer"
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH_DIR/inductor-cache"
export XDG_CACHE_HOME="$SCRATCH_DIR/xdg-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$TORCHINDUCTOR_CACHE_DIR" \
         "$XDG_CACHE_HOME"

# python/: sitecustomize.py + dsv41_patches.py (rewrites of a few vLLM modules at import time, written to an overlay
# directory under SCRATCH_DIR), the scheduler (dsv41_sched.py), the worker CPU-affinity helper, the DeepGEMM kernel
# pre-compiler and the /health warm-up gate.
export PYTHONPATH="$HERE/python${PYTHONPATH:+:$PYTHONPATH}"
export DSV41_OVERLAY_DIR="$SCRATCH_DIR/dsv41-overlay"
# Lenient speculative acceptance factor (1.0 = the exact test; see README).
export DSV41_LENIENT="${DSV41_LENIENT:-1.5}"

# GPU type: 8 x H200 (141 GB) or 8 x H100 (80 GB). The H100 settings are the ones measured on H100; the H200 ones use
# its extra memory for CUDA graphs of prompt steps, more sequences and drafts at every load.
GPU_MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)
case "${GPU_MEM_MIB:-0}" in ''|*[!0-9]*) GPU_MEM_MIB=0 ;; esac
if [ -n "${DSV41_PROFILE:-}" ]; then PROFILE="$DSV41_PROFILE"
elif [ "$GPU_MEM_MIB" -ge 120000 ]; then PROFILE=h200
else PROFILE=h100; fi
echo "dsv41: GPU memory ${GPU_MEM_MIB} MiB -> profile $PROFILE" >&2

if [ "$PROFILE" = "h200" ]; then
  # Indexed Humming MoE GEMM (the EP default is grouped_contiguous).
  export VLLM_HUMMING_MOE_GEMM_TYPE="${VLLM_HUMMING_MOE_GEMM_TYPE:-indexed}"
  # 5 drafts per request at every load, trimmed per request by adaptive verification (exact; it only decides how
  # many of the drafts to verify).
  DEF_SPEC='{"method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic",
    "enable_adaptive_verification": true,
    "num_speculative_tokens_per_batch_size": [[1, 1024, 5]]}'
  MAX_SEQS=512
  # CUDA graphs: FULL graphs for every verification/decode batch, PIECEWISE graphs for prompt and mixed steps up to
  # 4,096 tokens (an eager step costs about 40 ms of CPU launch time).
  CAPTURE_SIZES="1, 2, 4, 6, $(seq -s ', ' 8 8 248), $(seq -s ', ' 256 16 512), $(seq -s ', ' 544 32 1024), $(seq -s ', ' 1088 64 1536), $(seq -s ', ' 1664 128 2048), $(seq -s ', ' 2304 256 4096)"
  DEF_BSS=1
  # 8,192-token steps while only short prompts (at most 4,096 tokens of work each) are waiting or prefilling, 16,384
  # otherwise (python/dsv41_sched.py).
  export DSV41_BUDGET_SMALL="${DSV41_BUDGET_SMALL:-8192}"
  DG_MAX_ROWS=3072
else
  DEF_SPEC='{"method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic",
    "num_speculative_tokens_per_batch_size": [[1, 32, 5], [33, 160, 3], [161, 1024, 0]]}'
  MAX_SEQS=256
  CAPTURE_SIZES="1, 2, 4, 6, 12, 24, $(seq -s ', ' 8 8 248), $(seq -s ', ' 256 16 512), 576, 640, 704, 768, 800, 896, 1024"
  DEF_BSS=0
  DG_MAX_ROWS=1536
fi
SPEC_CONFIG="${DSV41_SPEC_CONFIG:-$DEF_SPEC}"
DEF_COMP="{\"cudagraph_capture_sizes\": [$CAPTURE_SIZES], \"decoder_replay_cudagraph_capture_sizes\": [128, 256, 384, 512, 768, 1024]}"
COMPILATION_CONFIG="${DSV41_COMPILATION_CONFIG:-$DEF_COMP}"
# Prefill indexer rows are split across the 8 ranks from 1,024 rows on (the indexer is replicated per rank).
ATTN_CONFIG='{"indexer_tp_shard_min_rows": 1024}'

# DeepGEMM's paged-MQA scheduling-metadata kernel is JIT-compiled per decode-row count (multiples of 32); compile all
# of them into the shared JIT cache before the engine starts (one process per GPU, about 30 s), so no step of the
# service waits for a compile.
if [ "${DSV41_DG_PRECOMPILE:-1}" = "1" ]; then
  NG=$(nvidia-smi -L 2>/dev/null | wc -l || echo 1); [ "$NG" -ge 1 ] || NG=1
  pids=()
  for ((i = 0; i < NG; i++)); do
    CUDA_VISIBLE_DEVICES=$i DSV41_PATCHES=0 timeout 300 python3 "$HERE/python/dg_precompile.py" --max-rows "$DG_MAX_ROWS" \
      --shard "$i" --num-shards "$NG" > "$SCRATCH_DIR/dg_precompile.$i.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || true; done
fi

# /health answers 503 until the start-up warm-up has run (python/warmup_gate.py); everything else is served.
export DSV41_WARMUP_FLAG="$SCRATCH_DIR/warmup-pending-$PORT"
if [ "${DSV41_WARMUP:-1}" = "1" ]; then
  touch "$DSV41_WARMUP_FLAG"
  python3 "$HERE/python/warmup.py" --host "$HOST" --port "$PORT" --model "$SERVED_NAME" --flag "$DSV41_WARMUP_FLAG" \
    --profile "$PROFILE" > "$SCRATCH_DIR/warmup-$PORT.log" 2>&1 &
else
  rm -f "$DSV41_WARMUP_FLAG"
fi

EXTRA_ARGS=()
if [ "${DSV41_BSS:-$DEF_BSS}" = "1" ]; then
  # Batch-sharded sampling: each rank samples and verifies its slice of the requests instead of all of them (exact;
  # Model Runner V2 only, which vLLM would otherwise not pick with this option).
  export VLLM_USE_V2_MODEL_RUNNER=1
  EXTRA_ARGS+=(--enable-batch-sharded-sampling)
fi

exec vllm serve "$MODEL_DIR" \
  --served-model-name "$SERVED_NAME" \
  --host "$HOST" --port "$PORT" \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --language-model-only \
  --tokenizer-mode deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --load-format instanttensor \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 --max-num-seqs "$MAX_SEQS" \
  --attention-config "$ATTN_CONFIG" \
  --speculative-config "$SPEC_CONFIG" \
  --compilation-config "$COMPILATION_CONFIG" \
  --scheduler-cls dsv41_sched.DSV41Scheduler \
  --middleware warmup_gate.health_gate \
  "${EXTRA_ARGS[@]}"
