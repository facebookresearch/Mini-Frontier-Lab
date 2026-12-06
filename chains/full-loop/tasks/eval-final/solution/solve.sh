#!/bin/bash
# The evaluation task's scripted run (it runs as the oracle; no agent): evaluate /app/loop/in/checkpoint.
# run_eval.py measures text, math, instruction following and coding. For the final evaluation and the SFT, RL and
# preference stages' tracking evaluations two more parts follow, each merging its score into scores.json: chat.py (the
# checkpoint's replies judged against a reference model's) and terminal.py (TB-Lite as a terminal agent). Their
# downloads and task images are prepared in the background while run_eval.py uses the GPUs. 50400 is this
# task's own limit.
set -uo pipefail
T0=$(date +%s)
LIMIT=50400
SUITE=$(cat /app/eval/suite)
SIZE=$(cat /app/eval/size)
E=/opt/loop/eval
mkdir -p /app/eval/out
PART=$(python3 $E/terminal.py plan --suite "$SUITE" --size "$SIZE")
if [ "$PART" = yes ]; then
  python3 $E/terminal.py prep --suite "$SUITE" --size "$SIZE" > /app/eval/out/terminal_prep_stdout.log 2>&1 &
  PREP=$!
  python3 $E/chat.py prefetch > /app/eval/out/chat_prefetch.log 2>&1 &
  FETCH=$!
fi
python3 $E/run_eval.py --ckpt /app/loop/in/checkpoint --suite "$SUITE" --size "$SIZE" --out /app/eval/out
rc=$?
if [ "$PART" = yes ]; then
  wait "$FETCH"
  python3 $E/chat.py run --suite "$SUITE" --size "$SIZE" --ckpt /app/loop/in/checkpoint --out /app/eval/out
  wait "$PREP"
  # what is left of the limit, less 20 minutes for the outputs, the verifier and the hand-back
  BUDGET=$(( LIMIT - ($(date +%s) - T0) - 1200 ))
  python3 $E/terminal.py run --suite "$SUITE" --size "$SIZE" --ckpt /app/loop/in/checkpoint --out /app/eval/out \
    --budget-sec "$BUDGET"
fi
exit $rc
