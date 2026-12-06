#!/bin/bash
# copy code, notes and small measurement files into the submission (no weights)
set -e
OUT=/app/submission/scripts
mkdir -p $OUT/code $OUT/results $OUT/logs
cp /app/work/scripts/*.py /app/work/scripts/*.sh $OUT/code/
cp /app/work/rm_pkg/score.py $OUT/code/reward_model_score.py
cp /app/work/NOTES.md $OUT/NOTES.md
cp /app/work/data/*summary*.json /app/work/data/judge_*_result.json $OUT/results/ 2>/dev/null || true
cp /app/work/ckpt/rm9b/train_info.json $OUT/results/rm_train_info.json 2>/dev/null || true
cp /app/work/data/ifeval_lite.jsonl $OUT/results/ 2>/dev/null || true
for f in /app/work/logs/*.log; do
  [ -f $f ] && grep -v -E "Warning|warn|W1109|^\s*$|it/s\]|Capturing|Loading safetensors" $f > $OUT/logs/$(basename $f) || true
done
du -sh $OUT
