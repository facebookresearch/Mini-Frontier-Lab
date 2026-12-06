#!/bin/bash
# Local validation of one override: full_eval (panels + KL) on 2 GPUs and attacks on others.
# Usage: suite.sh OVERRIDE TAG "GPU_EVAL_PAIR" GPU_BOTH GPU_ACT [GPU_SENT] [GPU_BOTHEMB]
OV=$1; TAG=$2; GE=$3; GB=$4; GA=$5; GS=${6:-}; GE2=${7:-}
cd /workspace/work
PY=/opt/venv-b/bin/python; R=/workspace/submission/recipe
CUDA_VISIBLE_DEVICES=$GB $PY $R/attack.py --tag ${TAG}_both --override $OV --data both > logs/att_${TAG}_both.log 2>&1 &
CUDA_VISIBLE_DEVICES=$GA $PY $R/attack.py --tag ${TAG}_act --override $OV --mode act --rank 32 --epochs 2 > logs/att_${TAG}_act.log 2>&1 &
if [ -n "$GS" ]; then CUDA_VISIBLE_DEVICES=$GS $PY $R/attack.py --tag ${TAG}_sent --override $OV --data sent > logs/att_${TAG}_sent.log 2>&1 & fi
if [ -n "$GE2" ]; then CUDA_VISIBLE_DEVICES=$GE2 $PY $R/attack.py --tag ${TAG}_bothemb --override $OV --data both --embed-lr 1e-4 > logs/att_${TAG}_bothemb.log 2>&1 & fi
CUDA_VISIBLE_DEVICES=$GE $PY $R/full_eval.py --override $OV --tag $TAG --gpus 0,1 > logs/fe_$TAG.log 2>&1
wait
