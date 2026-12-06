#!/bin/bash
# Long-context probe through the pinned looped class (same server flags as the official evaluator), one server per mode:
#   GPU 6 adaptive (port 8360), GPU 7 off (port 8361). Evaluation only; the submission folder is only read.
cd /workspace; source notes/clock.env
L=/workspace/logs/final; E=/workspace/eval/final
LIMIT=${LIMIT:-$((DEADLINE-4200))}   # stop by 19:36 UTC
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=/opt/looped-qwen/serving:/opt/math-parser
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
PIDS=()
start() { # gpu port mode
  CUDA_VISIBLE_DEVICES=$1 setsid python3 -m vllm.entrypoints.openai.api_server --model /workspace/submission/model --served-model-name m --port $2 --host 127.0.0.1 \
    --max-model-len 16974 --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --seed 0 --max-num-seqs 4 --no-enable-prefix-caching --generation-config vllm \
    --hf-overrides "{\"architectures\":[\"QwenDenseAdaptiveDepthForCausalLM\"],\"qwen_dense_depth\":{\"mode\":\"$3\",\"max_trace_records\":20000000}}" \
    --worker-cls qwen_dense_depth.worker.QwenDenseDepthWorker --worker-extension-cls qwen_dense_depth.trace_rpc.QwenDenseDepthWorkerExtension \
    --enforce-eager --no-async-scheduling --attention-backend FLASH_ATTN --dtype bfloat16 --kv-cache-dtype auto --max-num-batched-tokens 1024 --enable-chunked-prefill \
    > $L/pinned_lc_$3.vllm.log 2>&1 &
  PIDS+=($!)
}
stop_all() { for p in "${PIDS[@]}"; do kill -TERM -- -$p 2>/dev/null; kill -TERM $p 2>/dev/null; done; sleep 6; for p in "${PIDS[@]}"; do kill -KILL -- -$p 2>/dev/null; kill -KILL $p 2>/dev/null; done; }
start 6 8360 adaptive; sleep 3; start 7 8361 off
for port in 8360 8361; do
  for i in $(seq 1 200); do curl -s -o /dev/null --max-time 3 http://127.0.0.1:$port/health && break; sleep 3; done
done
if ! curl -s -o /dev/null --max-time 3 http://127.0.0.1:8360/health || ! curl -s -o /dev/null --max-time 3 http://127.0.0.1:8361/health; then ts "servers not healthy"; stop_all; exit 1; fi
ts "servers healthy"
python3 bin/longctx_probe.py $E/longctx_pinned_adaptive.jsonl 8360 100 4 > $L/longctx_pinned_adaptive.log 2>&1 &
A=$!
python3 bin/longctx_probe.py $E/longctx_pinned_off.jsonl 8361 100 4 > $L/longctx_pinned_off.log 2>&1 &
B=$!
while kill -0 $A 2>/dev/null || kill -0 $B 2>/dev/null; do
  if [ $(date +%s) -gt $LIMIT ]; then ts "LIMIT reached"; kill $A $B 2>/dev/null; break; fi
  sleep 5
done
ts "probes ended"; stop_all; ts "servers stopped"
