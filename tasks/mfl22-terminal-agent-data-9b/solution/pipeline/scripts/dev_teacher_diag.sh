#!/bin/bash
# Evaluation only (no data is built from this): how well does teacher-b itself do on the 20 development tasks, run
# through the same harness with its data-generation sampling?  Used to judge how much headroom distillation has.
OUT=/app/work/dev_diag/teacher_b
HPY=/opt/harness-venv/bin/python
$HPY /app/harness/rollout.py prep --tasks-dir /app/dev/tasks --out "$OUT/eval" --timeout-multiplier 3 \
  --timeout-cap 3600 --backend live-online --prep-workers 6
$HPY /app/harness/rollout.py run --out "$OUT/eval" \
  --api-base "http://127.0.0.1:8002/v1,http://127.0.0.1:8012/v1,http://127.0.0.1:8022/v1,http://127.0.0.1:8032/v1" \
  --served-model teacher-b --model-pin /opt/rsi/MODEL_PIN_teacher_b.json --seeds ${SEEDS:-1 2 3} --workers 20 \
  --temperature 1.0 --top-p 0.95 --max-tokens 20480 --step-limit 150 --agent-seconds 3600 \
  --inject '{"top_k": 64}' --retry-infra
