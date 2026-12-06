#!/usr/bin/env bash
# Replay actor-refit, general sampling controls and disabled-drafter checks.
# Use one idle GPU. This program temporarily applies and restores the overlays.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd);stack=$(cd "$src/../../../.." && pwd)
out=$(realpath -m "${1:?choose a new worker-test directory below /app/work}")
case "$out" in /app/work/*) ;; *) echo "choose a directory below /app/work" >&2;exit 2;;esac
mkdir -p "$out"
if [ -n "$(ls -A "$out")" ];then echo "worker-test directory is not empty" >&2;exit 2;fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export FP8OPUS_TEXT_ONLY=1 VLLM_USE_DEEP_GEMM_E8M0=0 PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}"
tool=/app/recipes/apply_engine_overlays.py
trap 'python3 "$tool" --restore > "$out/restored.json"' EXIT
python3 "$tool" "$stack/engine_overlays" > "$out/applied.json"
export RSI_SPECULATION=on
python3 "$src/mutable_target.py" "$out/mutable" on --sleep-refit
python3 "$src/test_controls.py" "$out/custom_controls.json"
python3 "$src/test_controls.py" "$out/builtin_controls.json" --builtin
export RSI_SPECULATION=off
python3 "$src/check_off_clean.py" "$out/no_draft.json"
python3 "$tool" --restore > "$out/restored_before_stock.json"
python3 "$src/check_off_clean.py" "$out/no_draft_stock.json" --stock
python3 "$src/compare_off.py" "$out"
python3 "$src/mutable_target.py" "$out/mutable" replay
