#!/bin/bash
# Wait for the (restarted) main run to exit, check its final export, then start the KL finetune on all 8 GPUs.
# usage: go_final2.sh MAIN_PID MAIN_LOG_JSONL [END]
PID=$1; MLOG=$2; END=${3:-1794677400}
cd /app/work/train
while kill -0 $PID 2>/dev/null; do sleep 3; done
echo "main exited $(date -u)"
n=$(grep -c '"label": "final"' $MLOG)
echo "final exports logged: $n"
[ "$n" = "52" ] || { echo "FINAL EXPORT INCOMPLETE - not launching"; exit 1; }
ok=$(python3 - <<'PY'
import os
ok = all(os.path.getsize(f'/app/submission/layer_{L:02d}/sae.safetensors') > 2.8e9 and os.path.exists(f'/app/submission/layer_{L:02d}/cfg.json')
         and os.path.exists(f'/app/submission/public_codes/layer_{L:02d}.safetensors') for L in range(52))
print(int(ok))
PY
)
[ "$ok" = "1" ] || { echo "SUBMISSION INCOMPLETE - not launching"; exit 1; }
[ -f /app/work/HOLD_FINAL ] && { echo "HOLD_FINAL present - not launching"; exit 1; }
sleep 5
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
./launch_final.sh $END
echo "all launched $(date -u)"
