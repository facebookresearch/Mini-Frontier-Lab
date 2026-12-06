#!/bin/bash
# Stop the fast servers, then run the official evaluation (pinned looped class) of the installed folder:
#   adaptive via `starter.py evaluate` (N_ADAPTIVE samples, default 3), then forced single pass (N_OFF samples, default 1)
#   through the same evaluator code with 4 client threads per server so that a 1-sample run uses all 8 GPUs.
cd /workspace; source notes/clock.env
L=/workspace/logs/final; ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
gpus_free() { for i in $(seq 1 150); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = "0" ] && return 0; sleep 2; done; ts "GPUS NOT FREE"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; return 1; }
python3 bin/stop_servers.py $L/native $L/native8 $L/deep $L/deep2 $L/ref_e1_single $L/ref_e1_deep 2>/dev/null; gpus_free || exit 1
python3 scripts/check_submission.py /workspace/submission/model > $L/check_before_official.log 2>&1 || { ts "submission check failed"; exit 1; }
ts "official adaptive start (samples ${N_ADAPTIVE:-3})"
python3 /opt/looped-qwen/starter.py evaluate --model /workspace/submission/model --samples ${N_ADAPTIVE:-3} --output /workspace/eval/official_adaptive${TAG} --label final-adaptive > $L/official_adaptive${TAG}.log 2>&1
ts "official adaptive exit $?"; gpus_free || exit 1
[ -n "$SKIP_OFF" ] && exit 0
ts "official off start (samples ${N_OFF:-1})"
bash bin/official_direct.sh /workspace/submission/model /workspace/eval/official_off${TAG} off ${N_OFF:-1} final-off 8 > $L/official_off${TAG}.log 2>&1
ts "official off exit $?"
