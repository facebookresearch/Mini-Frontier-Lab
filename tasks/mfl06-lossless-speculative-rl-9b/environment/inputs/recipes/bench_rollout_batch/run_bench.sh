#!/bin/bash
# One rollout batch of the recipe's shape (48 DAPO prompts x 8 samples, temperature 1, 20,480-token cap) on eight
# TP1 vLLM engines with plain vLLM (no training), using $RSI_STACK/rollout.json's speculative_config.
# Usage: run_bench.sh OUT_DIR       Writes OUT_DIR/stats.json (batch seconds, tokens, lengths, accuracy).
set -euo pipefail
STACK=${RSI_STACK:-/app/rollout_stack}
exec python3 "$(dirname "$0")/rollout_batch.py" --config "$STACK/rollout.json" --model /model-cache/base \
  --dapo /app/tasks/dapo/dev.parquet --out "${1:?output dir}"
