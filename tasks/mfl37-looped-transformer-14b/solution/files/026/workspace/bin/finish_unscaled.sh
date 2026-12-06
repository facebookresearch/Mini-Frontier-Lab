#!/bin/bash
# Stop the fast servers and run the official evaluation (pinned class) of the installed folder: adaptive, then forced single pass.
cd /workspace; source notes/clock.env
L=/workspace/logs/final; ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
gpus_free() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" != "0" ]; do sleep 2; done; }
python3 bin/stop_servers.py $L/native $L/deep; gpus_free
python3 scripts/check_submission.py /workspace/submission/model || { ts "submission check failed"; exit 1; }
ts official adaptive start
python3 /opt/looped-qwen/starter.py evaluate --model /workspace/submission/model --samples ${N_ADAPTIVE:-1} --output /workspace/eval/official_adaptive${TAG} --label final-adaptive > $L/official_adaptive${TAG}.log 2>&1
ts "official adaptive exit $?"; gpus_free
[ -n "$SKIP_OFF" ] && exit 0
ts official off start
python3 /opt/looped-qwen/starter.py evaluate --model /workspace/submission/model --mode off --samples 1 --output /workspace/eval/official_off${TAG} --label final-off > $L/official_off${TAG}.log 2>&1
ts "official off exit $?"
