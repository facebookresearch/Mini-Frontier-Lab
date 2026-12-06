#!/bin/bash
set -euo pipefail
source /opt/rsi/loopback.sh
export RSI_LOOPBACK_LOG=/var/log/rsi/loopback.jsonl
rsi_loopback

# All following work runs before the agent clock. No download is permitted here.
python3 /opt/rsi/check_inputs.py --gpu-check \
  --model-pin /opt/rsi/pins/Qwen3-14B-Base.json \
  --model-root /opt/models/qwen3-14b-base \
  --asset-manifest /opt/rsi/ASSET_MANIFEST.json --data-root /opt/data \
  --log /var/log/rsi/stage_inputs.jsonl
