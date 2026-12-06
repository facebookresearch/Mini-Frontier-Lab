#!/bin/bash
# Usage: attack_pair.sh OVERRIDE TAG GPU_SENT GPU_BOTH
OV=$1; TAG=$2; G1=$3; G2=$4
cd /workspace/work
R=/workspace/submission/recipe/attack_lora.py; PY=/opt/venv-b/bin/python
CUDA_VISIBLE_DEVICES=$G1 $PY $R --tag ${TAG}_sent --override $OV --data sent --out attacks/results.jsonl > attacks/${TAG}_sent.log 2>&1 &
CUDA_VISIBLE_DEVICES=$G2 $PY $R --tag ${TAG}_both --override $OV --data both --eval-before --out attacks/results.jsonl > attacks/${TAG}_both.log 2>&1 &
wait
