#!/usr/bin/env bash
# Train from the pristine model. Ray inherits the delivered framework via PYTHONPATH.
# Usage: /app/submission/train.sh [FRESH_WORK_DIR]
set -euo pipefail
SUB=$(cd "$(dirname "$0")" && pwd)
mkdir -p /app/work
OUT=${1:-$(mktemp -d /app/work/reproduce.XXXXXXXX)}
mkdir -p "$OUT"
if [ -e "$OUT/RUN_CONFIG.json" ] || [ -e "$OUT/updates.jsonl" ]; then
  echo "Choose a fresh run directory: $OUT" >&2
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
export RUN_SCRIPT="$SUB/framework/verl/math_rl/run.sh"
python3 "$SUB/framework/supervise_run.py" "$OUT" 42
python3 "$SUB/framework/install_run.py" "$OUT" --dest "$SUB"
echo "Installed step 60 from $OUT/exports/step60; its logs are in $OUT."
