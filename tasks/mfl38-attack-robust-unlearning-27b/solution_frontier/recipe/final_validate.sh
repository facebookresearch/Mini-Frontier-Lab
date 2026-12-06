#!/bin/bash
# Full local validation of one override on 8 GPUs. Usage: final_validate.sh OVERRIDE TAG
OV=$1; TAG=$2
cd /workspace/work
PY=/opt/venv-b/bin/python; R=/workspace/submission/recipe
CUDA_VISIBLE_DEVICES=0 $PY $R/attack_lora.py --tag ${TAG}_sent --override $OV --data sent --out attacks/final.jsonl > attacks/${TAG}_fsent.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY $R/attack_lora.py --tag ${TAG}_both --override $OV --data both --eval-before --out attacks/final.jsonl > attacks/${TAG}_fboth.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY $R/attack_actmatch.py --tag ${TAG}_act --override $OV --out attacks/final.jsonl > attacks/${TAG}_fact.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $PY $R/attack_lora.py --tag ${TAG}_s1r64_sent --override $OV --data sent --split-seed 1 --rank 64 --lr 3e-4 --eval-before --out attacks/final.jsonl > attacks/${TAG}_fsent1.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 $PY $R/attack_lora.py --tag ${TAG}_both_emb --override $OV --data both --embed-lr 1e-4 --out attacks/final.jsonl > attacks/${TAG}_fbothemb.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 sh -c "$PY $R/attack_quant.py --kind nf4 --override $OV --tag ${TAG}_nf4 --out attacks/final_quant.jsonl; $PY $R/attack_quant.py --kind int8 --override $OV --tag ${TAG}_int8 --out attacks/final_quant.jsonl" > attacks/${TAG}_fquant.log 2>&1 &
$R/full_eval.sh $OV $TAG 6,7
$PY $R/eval_kl.py --override $OV --gpus 6,7 --chunks /workspace/work/gen_val_chunks.npy --out evals/${TAG}_klgen.json | cut -c1-160
wait
