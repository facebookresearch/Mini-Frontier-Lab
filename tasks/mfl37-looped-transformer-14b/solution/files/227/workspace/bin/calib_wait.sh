#!/bin/bash
# After lane X of the endgame has released GPU 0: held-out pool NLL of the final model at several logit scales
# (two-pass unrolled copy first, then the single pass).  Evaluation only; stops as soon as the endgame evals have finished
# (bin/ablate.sh then needs GPU 0 and also sends TERM to the pid in logs/final/calib.pid).
cd /workspace; L=/workspace/logs/final; E=/workspace/eval/final
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
while ! grep -q "lane X finished" logs/endgame2.log 2>/dev/null; do sleep 5; done
HF=$(python3 -c "import json; print(json.load(open('/workspace/runs/B/training/FINAL_CHECKPOINT.json'))['path'])")/hf
for arm in deep single; do
  grep -q "endgame evals finished" logs/endgame2.log && { ts "endgame finished; no (more) calibration"; break; }
  M=/dev/shm/unroll_final; [ $arm = single ] && M=$HF
  for i in $(seq 30); do [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ] && break; sleep 2; done
  timeout 480 python3 bin/calib_nll.py $M 0 $E/calib_$arm.json ${NCAL:-264} 0.6,0.7,0.75,0.8,0.85,0.9,1.0,1.1,1.25,1.667 > $L/calib_$arm.log 2>&1 &
  echo $! > $L/calib.pid; wait $!
  ts "calibration $arm exit $?: $(tail -c 420 $L/calib_$arm.log | tr '\n' ' ')"
done
rm -f $L/calib.pid
