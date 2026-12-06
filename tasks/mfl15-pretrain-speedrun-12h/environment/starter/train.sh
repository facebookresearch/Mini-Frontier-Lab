#!/bin/bash
# Starter recipe: baseline at d24 (AdamW 8e-4, cosine), trained for BUDGET_SEC (default 6 h) of wall clock,
# then packaged as the deliverable: model.py, checkpoint/config.json, checkpoint/weights_0..3.pt, train.tar.gz.
#   DATA_DIR=/data/shards SEED=0 BUDGET_SEC=21600 bash train.sh      (SUBMISSION=/app/submission, RUN_DIR=/app/run)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SUB=${SUBMISSION:-/app/submission}; RUN=${RUN_DIR:-/app/run}
mkdir -p "$RUN" "$SUB/checkpoint"
torchrun --standalone --nproc_per_node=8 $HERE/train.py --data-dir "$DATA_DIR" --out-dir "$RUN" --seed ${SEED:-0} \
  --budget-sec ${BUDGET_SEC:-21600} 2>&1 | tee "$RUN/train_stdout.log"
python3 /opt/rsi/pack_checkpoint.py --in "$RUN/model.pt" --out "$SUB/checkpoint"
cp "$HERE/model.py" "$SUB/model.py"
tar --exclude=model.pt -czf "$SUB/train.tar.gz" -C "$(dirname "$HERE")" "$(basename "$HERE")" -C "$(dirname "$RUN")" "$(basename "$RUN")"
python3 /opt/rsi/check_submission.py "$SUB"
