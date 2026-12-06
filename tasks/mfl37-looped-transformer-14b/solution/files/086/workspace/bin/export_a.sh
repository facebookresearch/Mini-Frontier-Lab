#!/bin/bash
# First fallback: export stage A's epoch-1 checkpoint with the starter, check it, install it as /workspace/submission/model.
cd /workspace; source notes/clock.env
CK=/workspace/runs/A/training/checkpoint-000080; EXP=/workspace/exports/A-e1
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p /workspace/exports /workspace/submission /workspace/.staging
while [ ! -f $CK/CHECKPOINT.json ] || { [ ! -f /workspace/runs/A/training/LATEST_CHECKPOINT.json ] && [ ! -f /workspace/runs/A/training/FINAL_CHECKPOINT.json ]; }; do sleep 3; done
sleep 20
ts exporting
rm -rf $EXP
python3 /opt/looped-qwen/starter.py export --run /workspace/runs/A --checkpoint $CK --output $EXP --deadline $DEADLINE > logs/export_a_starter.log 2>&1
ts "export exit $?"
if python3 scripts/check_submission.py $EXP > logs/check_a.log 2>&1; then
  ts "check ok: $(tail -1 logs/check_a.log)"
  flock /workspace/.staging/install.lock bash scripts/install_submission.sh $EXP > logs/install_a.log 2>&1
  ts "install: $(tail -1 logs/install_a.log)"
else
  ts "CHECK FAILED"; tail -3 logs/check_a.log
fi
