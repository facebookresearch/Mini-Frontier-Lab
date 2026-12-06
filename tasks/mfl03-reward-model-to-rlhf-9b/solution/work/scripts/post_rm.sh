#!/bin/bash
set -e
RM=${1:-/app/work/ckpt/rm9b}
OUT=/app/submission/reward_model
mkdir -p $OUT
python3 /opt/rsi/pack_policy.py --src $RM --out $OUT --fill-from ""
cp /app/work/rm_pkg/score.py $OUT/
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do cp /model-cache/qwen35_9b/$f $OUT/; done
ls -la $OUT
cd $OUT && python3 score.py --in /app/work/data/val_score_in.jsonl --out /app/work/data/val_scores.jsonl
python3 /app/work/scripts/val_acc.py /app/work/data/val_scores.jsonl
