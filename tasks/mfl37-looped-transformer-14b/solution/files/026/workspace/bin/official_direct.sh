#!/bin/bash
# The official evaluator (pinned looped class, frozen gen_qwen.py, official seeds/contract), invoked exactly as starter.py evaluate
# builds it, except --per-server 4 instead of the default 64: with the default, a 1-sample run (167 requests) is taken entirely
# by the client threads of the first 3 servers and the other 5 GPUs sit idle.
# usage: official_direct.sh <model folder> <out dir> <mode adaptive|off|deep> <samples> <label> [servers=8] [extra args...]
M=$1; OUT=$2; MODE=$3; N=$4; LABEL=$5; S=${6:-8}; shift 6 2>/dev/null
cd /workspace
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=/opt/looped-qwen/serving:/opt/math-parser
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
exec python3 /opt/looped-qwen/serving/evaluate_dev.py --model $M --label $LABEL --set /opt/data/dev/DEV_SET_QWEN.jsonl --out $OUT \
  --samples $N --seed-base 83060000 --caps 16384 --servers $S --tp 1 --depth-mode $MODE --active-sequences 4 --per-server 4 "$@"
