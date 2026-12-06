#!/usr/bin/env bash
# Stock vLLM; all training prompts are drawn from public DAPO train.
set -eu
build_src=$(cd "$(dirname "$0")" && pwd)
work_dir=${BUILD_DIR:-/app/work}
mkdir -p "$work_dir/data" "$work_dir/logs"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false VLLM_USE_DEEP_GEMM_E8M0=0 FP8OPUS_TEXT_ONLY=1
python3 "$build_src/make_requests.py" --out "$work_dir/data/requests.json" --prompts 9216 --samples 1 --seed 1183
pids=()
for r in {0..7}; do
    CUDA_VISIBLE_DEVICES=$r python3 "$build_src/sample.py" "$r" "$work_dir/data/requests.json" "$work_dir/data/trajectories" > "$work_dir/logs/sample_$r.log" 2>&1 &
    pids+=($!)
    sleep 1
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
