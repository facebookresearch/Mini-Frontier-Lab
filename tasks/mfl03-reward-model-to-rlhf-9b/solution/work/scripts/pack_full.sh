#!/bin/bash
# make a vLLM-loadable full checkpoint (vision tower etc. filled from the start model) from a DPO output dir
set -e
SRC=$1; OUT=$2
python3 /opt/rsi/pack_policy.py --src $SRC --out $OUT
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja preprocessor_config.json video_preprocessor_config.json; do
  cp /model-cache/qwen35_9b/$f $OUT/
done
