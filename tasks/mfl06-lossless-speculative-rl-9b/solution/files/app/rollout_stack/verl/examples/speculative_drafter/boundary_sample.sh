#!/usr/bin/env bash
# Generate independent, disjoint DAPO *training* prompts with the frozen base.
# The sampler is already verified; the hook only records additional proposal inputs.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd); work_dir=${BUILD_DIR:-/app/work}
data_dir="$work_dir/boundary"; dest="$data_dir/data/trajectories"; mkdir -p "$dest"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false FP8OPUS_TEXT_ONLY=1 VLLM_USE_DEEP_GEMM_E8M0=0
python3 "$src/trace_runtime.py" "$work_dir/boundary_runtime" --bank
python3 "$src/make_requests.py" --out "$data_dir/requests.json" --prompts 4608 --samples 1 --seed 1183 --skip 9216
pids=()
for r in {0..7};do
 CUDA_VISIBLE_DEVICES=$r PYTHONPATH="$work_dir/boundary_runtime:${PYTHONPATH:-}" python3 "$src/sample_hints.py" \
   "$work_dir/ckpt/rich_t" "$data_dir/requests.json" "$dest" "$r" --batches 12 --depth 6 \
   > "$work_dir/logs/boundary_sample_$r.log" 2>&1 &
 pids+=($!)
 sleep .4
done
rc=0;for p in "${pids[@]}";do wait "$p" || rc=1;done
exit "$rc"
