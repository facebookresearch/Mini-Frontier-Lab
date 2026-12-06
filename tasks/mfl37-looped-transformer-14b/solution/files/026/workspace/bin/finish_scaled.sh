#!/bin/bash
# Scale branch: stop fast servers, norm-gain scaled copy of the final checkpoint -> one-update lr 1e-12 stage -> weight comparison
# -> starter export -> check -> install (the unscaled export stays installed until the scaled one has passed every check).
# usage: finish_scaled.sh [SCALE=0.85] [RUN=/workspace/runs/B]
cd /workspace; source notes/clock.env
S=${1:-0.85}; RUN=${2:-/workspace/runs/B}; TAG=final_s$(echo $S | tr -d .)
L=/workspace/logs/final; LOCK=/workspace/.staging/install.lock; ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
gpus_free() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" != "0" ]; do sleep 2; done; }
python3 bin/stop_servers.py $L/native $L/deep; gpus_free
CK0=$(python3 -c "import json; print(json.load(open('$RUN/training/FINAL_CHECKPOINT.json'))['path'])")
mkdir -p scaled; rm -rf scaled/$TAG runs/M_$TAG exports/$TAG
python3 bin/scale_copy.py $CK0/hf scaled/$TAG $S || { ts "scale copy failed"; exit 1; }
ts scaled copy written
bash bin/micro_stage.sh /workspace/scaled/$TAG /workspace/runs/M_$TAG > logs/micro_$TAG.log 2>&1
[ -f runs/M_$TAG/training/FINAL_CHECKPOINT.json ] || { ts "micro stage failed"; tail -5 logs/micro_$TAG.log; exit 1; }
CK=$(python3 -c "import json; print(json.load(open('/workspace/runs/M_$TAG/training/FINAL_CHECKPOINT.json'))['path'])")
ts micro stage checkpoint $CK
python3 bin/compare_weights.py /workspace/scaled/$TAG $CK/hf | tee $L/compare_$TAG.log
python3 - $L/compare_$TAG.log <<'PY' || { echo "weights changed in the micro stage - stopping"; exit 1; }
import json,sys
d=json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]); sys.exit(0 if d['max_abs_diff']<=1e-6 else 1)
PY
python3 bin/compare_weights.py $CK0/hf $CK/hf | tee -a $L/compare_$TAG.log
python3 /opt/looped-qwen/starter.py export --run /workspace/runs/M_$TAG --checkpoint $CK --output /workspace/exports/$TAG --deadline $DEADLINE > $L/export_$TAG.log 2>&1
echo "export exit $?" >> $L/export_$TAG.log
if python3 scripts/check_submission.py exports/$TAG > $L/check_$TAG.log 2>&1; then
  flock $LOCK bash scripts/install_submission.sh /workspace/exports/$TAG > $L/install_$TAG.log 2>&1; echo "install exit $?" >> $L/install_$TAG.log
  ts "scaled export: $(tail -1 $L/install_$TAG.log)"
else
  ts "CHECK FAILED - scaled export not installed"; exit 1
fi
