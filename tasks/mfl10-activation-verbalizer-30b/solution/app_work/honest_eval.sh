#!/bin/bash
# usage: honest_eval.sh <adapter> <tag> <gpu> [n]
set -e
AV=$1; TAG=$2; GPU=$3; N=${4:-768}
cd /app/work
OUT=evals/h_$TAG
READERS=sum=/app/work/ar/sum8,both2=/app/work/ar/both2_8,recent=/app/work/ar/recent8,para12=/app/work/ar/para12
CUDA_VISIBLE_DEVICES=$GPU python3 eval2.py --av $AV --n $N --out $OUT/raw --readers $READERS > logs/h_${TAG}_raw.log 2>&1
python3 - <<PY
import torch, json
d=torch.load('$OUT/raw/rank0.pt', weights_only=False)
with open('$OUT/para_in.jsonl','w') as f:
    for i,s in zip(d['idx'], d['san']): f.write(json.dumps({'idx':i,'text':s})+'\n')
PY
CUDA_VISIBLE_DEVICES=$GPU python3 paraphrase_vllm.py --inp $OUT/para_in.jsonl --out $OUT/para_out.jsonl > logs/h_${TAG}_para.log 2>&1
python3 - <<PY
import json
with open('$OUT/para_texts.jsonl','w') as f:
    for l in open('$OUT/para_out.jsonl'):
        x=json.loads(l); f.write(json.dumps({'idx':x['idx'],'text':x['para']})+'\n')
PY
CUDA_VISIBLE_DEVICES=$GPU python3 eval2.py --av none --n $N --texts-from $OUT/para_texts.jsonl --out $OUT/para --readers $READERS > logs/h_${TAG}_pread.log 2>&1
echo "== raw (sanitized)"; python3 summarize2.py $OUT/raw
echo "== paraphrased"; python3 summarize2.py $OUT/para
