#!/bin/bash
# Start one vLLM replica of a provided open model with the same flags as /opt/rsi/serve_teachers.sh, but with a
# configurable --max-num-seqs (the stock 32 leaves the GPUs far from saturated).
#   serve.sh <teacher-a|teacher-b> <gpus e.g. 0,1> <port> <max_num_seqs> [extra vllm flags...]
# This run used teacher-b only: 4 replicas of 2 GPUs each (ports 8002, 8012, 8022, 8032), --max-num-seqs 96.
set -uo pipefail
name=$1 gpus=$2 port=$3 seqs=${4:-96}
shift; shift; shift; [ $# -gt 0 ] && shift
MORE=("$@")
ntp=$(echo "$gpus" | tr ',' '\n' | wc -l)
COMMON=(--dtype bfloat16 --language-model-only --gpu-memory-utilization 0.88 --enable-prefix-caching
        --enable-auto-tool-choice --max-model-len 131072 --max-num-seqs "$seqs" --host 127.0.0.1
        --tensor-parallel-size "$ntp" --compilation-config '{"mode":"none","cudagraph_mode":"FULL_DECODE_ONLY"}')
case "$name" in
  teacher-a) EXTRA=(--gdn-prefill-backend triton --reasoning-parser qwen3 --tool-call-parser qwen3_coder) ;;
  teacher-b) EXTRA=(--reasoning-parser muse_glimmer --tool-call-parser muse_glimmer) ;;
  *) echo "unknown model $name"; exit 2 ;;
esac
if curl -sf "http://127.0.0.1:$port/health" > /dev/null; then echo "$name:$port already running"; exit 0; fi
CUDA_VISIBLE_DEVICES=$gpus setsid vllm serve "/model-cache/$name" --served-model-name "$name" --port "$port" \
  "${COMMON[@]}" "${EXTRA[@]}" "${MORE[@]}" > "/var/log/rsi/$name-$port.log" 2>&1 < /dev/null &
echo $! > "/var/log/rsi/$name-$port.pid"
echo "started $name on GPUs $gpus port $port (max-num-seqs $seqs), pid $!"
