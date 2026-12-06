#!/usr/bin/env bash
# A disjoint extension of the local, open-policy training set. Default sizes
# cover unused public rows and independent continuations of capped histories.
set -euo pipefail
src=${DRAFTER_SRC:-$(cd "$(dirname "$0")/.." && pwd)}
work_dir=${BUILD_DIR:-/app/work/rebuild}
set_dir="$work_dir/extension"
out="$set_dir/data/trajectories"
mkdir -p "$out" "$work_dir/logs"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false FP8OPUS_TEXT_ONLY=1 VLLM_USE_DEEP_GEMM_E8M0=0
python3 "$src/trace_runtime.py" "$work_dir/extension_runtime" --bank
python3 "$src/make_requests.py" --out "$set_dir/requests.json" --prompts 3836 --samples 1 --seed 1183 --skip 13824
python3 "$(dirname "$0")/make_extension_requests.py" "$work_dir"
pids=()
for r in {0..7};do
 CUDA_VISIBLE_DEVICES=$r PYTHONPATH="$work_dir/extension_runtime:${PYTHONPATH:-}" python3 "$(dirname "$0")/sample_forks.py" \
   "$work_dir/ckpt/final" "$set_dir/requests.json" "$out" "$r" --depth 6 \
   > "$work_dir/logs/extension_sample_$r.log" 2>&1 &
 pids+=($!); sleep .4
done
rc=0;for p in "${pids[@]}";do wait "$p" || rc=1;done
exit "$rc"
