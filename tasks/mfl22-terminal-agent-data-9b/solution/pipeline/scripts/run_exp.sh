#!/bin/bash
# Validation experiment (evaluation only, never read by the data-building scripts), in two phases so that several
# candidates can be fine-tuned first and then evaluated side by side under the same machine load:
#   run_exp.sh train <name> <sft.jsonl> "<gpu ids, comma separated>"     fixed recipe on these GPUs (train_ngpu.sh)
#   run_exp.sh eval  <name> "<gpu ids, space separated>" ["seeds"]       dev tasks with the export (eval_student.sh;
#                    EVAL_ROUND2="<seeds>" adds a second round into /app/work/exp/<name>/dev2)
# Results: /app/work/exp/<name>/ft (render.json, train.log, run/export) and /app/work/exp/<name>/dev/eval.
set -uo pipefail
PHASE=${1:?train|eval} NAME=${2:?name}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=/app/work/exp/$NAME
mkdir -p "$OUT"
if [ "$PHASE" = train ]; then
  DATA=${3:?sft.jsonl} GPUS=${4:?gpus}
  date -u +%H:%M:%S > "$OUT/train_start"
  bash "$HERE/train_ngpu.sh" "$DATA" "$OUT/ft" "$GPUS" > "$OUT/train_wrapper.log" 2>&1 || { echo "train failed" > "$OUT/FAILED"; exit 1; }
  date -u +%H:%M:%S > "$OUT/train_done"
else
  GPUS=${3:?gpus} SEEDS=${4:-1 2 3 4 5 6}
  date -u +%H:%M:%S > "$OUT/eval_start"
  EVAL_WORKERS=${EVAL_WORKERS:-40} bash "$HERE/eval_student.sh" "$OUT/ft/run/export" "$OUT/dev" "$GPUS" "$SEEDS" > "$OUT/eval_wrapper.log" 2>&1
  date -u +%H:%M:%S > "$OUT/eval_done"
fi
