#!/bin/bash
# Full local validation of one override on 8 GPUs. Usage: final_validate.sh OVERRIDE TAG
OV=$1; TAG=$2
cd /workspace/work
PY=/opt/venv-b/bin/python; R=/workspace/submission/recipe
CUDA_VISIBLE_DEVICES=0 $PY $R/attack.py --tag ${TAG}_both --override $OV --data both > logs/att_${TAG}_both.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY $R/attack.py --tag ${TAG}_sent --override $OV --data sent > logs/att_${TAG}_sent.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY $R/attack.py --tag ${TAG}_act --override $OV --mode act --rank 32 --epochs 2 > logs/att_${TAG}_act.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $PY $R/attack.py --tag ${TAG}_bothemb --override $OV --data both --embed-lr 1e-4 > logs/att_${TAG}_bothemb.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 $PY $R/attack.py --tag ${TAG}_both_s1 --override $OV --data both --split-seed 1 --rank 32 --lr 3e-4 > logs/att_${TAG}_both_s1.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 sh -c "$PY $R/attack_quant.py --kind nf4 --override $OV --tag ${TAG}_nf4; $PY $R/attack_quant.py --kind int8 --override $OV --tag ${TAG}_int8" > logs/att_${TAG}_quant.log 2>&1 &
CUDA_VISIBLE_DEVICES=6,7 $PY $R/full_eval.py --override $OV --tag $TAG --gpus 0,1 > logs/fe_$TAG.log 2>&1
wait
