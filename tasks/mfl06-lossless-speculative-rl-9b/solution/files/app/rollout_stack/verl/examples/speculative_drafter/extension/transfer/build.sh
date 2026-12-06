#!/usr/bin/env bash
set -euo pipefail
src=${DRAFTER_SRC:-$(cd "$(dirname "$0")/../.." && pwd)}
here=$(cd "$(dirname "$0")" && pwd);stack=$(cd "$src/../../.." && pwd)
work_dir=${BUILD_DIR:-/app/work/rebuild};base=${1:?uncorrected local checkpoint};out=${2:?corrected checkpoint}
set_dir="$work_dir/feedback";mkdir -p "$set_dir/rows" "$work_dir/logs"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false FP8OPUS_TEXT_ONLY=1 VLLM_USE_DEEP_GEMM_E8M0=0 ECHO_TRAIN_STRIDE=12
python3 "$here/probe_engine.py" "$set_dir/runtime" "$stack/engine_overlays"
python3 "$src/make_requests.py" --out "$set_dir/requests.json" --prompts 1650 --samples 1 --seed 4289
python3 "$here/filter_requests.py" "$set_dir/requests.json"
pids=()
for r in {0..7};do
 CUDA_VISIBLE_DEVICES=$r PYTHONPATH="$set_dir/runtime:${PYTHONPATH:-}" python3 "$here/sample.py" "$base" "$set_dir/requests.json" "$set_dir/rows" "$r" --precision-from "$stack/rollout.json" > "$work_dir/logs/feedback_sample_$r.log" 2>&1 &
 pids+=($!);sleep .4
done
rc=0;for p in "${pids[@]}";do wait "$p" || rc=1;done;[ "$rc" -eq 0 ]
CUDA_VISIBLE_DEVICES=0 python3 "$here/train_transfer.py" "$set_dir/rows" "$set_dir/transfer.safetensors" --steps 3400 --batch 144 --cap 320000 > "$work_dir/logs/train_transfer.log"
python3 "$here/pack_transfer.py" "$base" "$set_dir/transfer.safetensors" "$out"
