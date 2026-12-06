#!/bin/bash
# Stage B: epochs 2-5 from the epoch-1 weights, fresh optimizer, 10-update ramp; pool view + forced rows + extra pool rows + rehearsal mix.
# Same launch as the reference recipe; the row list adds the 264 dev-monitor pool rows and the 234 long verified pool solutions cut
# at the grader's forcing point (answer only supervised).  F1 rows only when gen/stageB/USE_F1 exists.
cd /workspace
S=/workspace/gen/stageB
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
gpu_busy() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l; }
while [ ! -f logs/pause1/PAUSE_DONE ]; do sleep 2; done
ts pause done
python3 bin/build_mix.py ${MIX_ARGS:-} > logs/build_mix.log 2>&1 || { ts build_mix failed; exit 1; }
python3 bin/decide_f1.py > logs/decide_f1.log 2>&1; tail -1 logs/decide_f1.log
ROWS=$S/pool_extra.jsonl,$S/pool_devtail.jsonl,$S/mix_rows.jsonl
[ -s $S/pool_consensus.jsonl ] && ROWS=$ROWS,$S/pool_consensus.jsonl
[ -s $S/pool_devmon.jsonl ] && [ ! -f $S/NO_DEVMON ] && ROWS=$ROWS,$S/pool_devmon.jsonl
[ -s $S/F2_rows.jsonl ] && [ ! -f $S/NO_F2 ] && ROWS=$ROWS,$S/F2_rows.jsonl
[ -s $S/F1_rows.jsonl ] && [ -f $S/USE_F1 ] && ROWS=$ROWS,$S/F1_rows.jsonl
[ -s $S/onp_rows.jsonl ] && [ -f $S/USE_ONP ] && ROWS=$ROWS,$S/onp_rows.jsonl
python3 bin/check_rows.py $ROWS > logs/check_rows.log 2>&1
grep -q "bad 0" logs/check_rows.log || { ts row check failed; exit 1; }
tail -1 logs/check_rows.log
while [ -f $S/HOLD ]; do sleep 2; done
while [ "$(gpu_busy)" != "0" ]; do sleep 2; done
ts launching stage B with $ROWS
exec python3 bin/launch.py /workspace/runs/B --epochs 5 --global-batch-size 128 --band-start 12 --band-end 24 --halt-weight 0 --continue-bias 4 --loop-threshold 0 \
  --forced-fraction 0.15 --pack-tokens 16384 --pack-rows 24 --dev-rows 264 --self-rows $ROWS \
  --init-weights /workspace/runs/A/training/checkpoint-000080/hf --start-epoch 1 --restart-warmup 10
