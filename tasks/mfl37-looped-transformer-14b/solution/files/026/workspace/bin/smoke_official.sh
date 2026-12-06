#!/bin/bash
# usage: smoke_official.sh <model folder> <out dir> [limit=4] [mode=adaptive]
# First N dev problems through the pinned looped class (same code path and environment as `starter.py evaluate`,
# but one server on GPU 0 instead of eight). Serving check only - not an accuracy measurement.
M=$1; OUT=$2; N=${3:-4}; MODE=${4:-adaptive}
cd /workspace
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=/opt/looped-qwen/serving:/opt/math-parser
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
exec python3 /opt/looped-qwen/serving/evaluate_dev.py --model $M --label smoke --set /opt/data/dev/DEV_SET_QWEN.jsonl --out $OUT \
  --samples 1 --seed-base 83060000 --caps 16384 --servers 1 --tp 1 --depth-mode $MODE --active-sequences 4 --limit $N
