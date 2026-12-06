#!/usr/bin/env bash
# Offline end-to-end recipe. Reuses only bundled open-model-generated text by default, never weights.
# Set USE_BUNDLED_GENERATION=0 to regenerate all teacher data from the supplied untouched model.
set -euo pipefail
RECIPE=$(cd "$(dirname "$0")" && pwd)
grep -q "$(hostname)" /etc/hosts || echo "127.0.0.1 $(hostname)" >> /etc/hosts
mkdir -p /app/submission
[ -f /app/submission/README.md ] || cp "$RECIPE/README.submission.md" /app/submission/README.md
export WORK=${WORK:-/app/work/reference_final}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
exec /usr/bin/python -u "$RECIPE/run_recipe.py" --plan "$RECIPE/final_plan.json" "$@"
