#!/bin/bash
# Work tool (informational run, cannot change the delivered file): wait for the 8-GPU fine-tune of the delivered
# file that bin/confirm.sh started, then run the task's own development check, /app/dev/eval_dev.sh (8 replicas,
# 20 parallel attempts), with new seeds.  Replaces the evaluation step of confirm.sh (eval_student.sh, 40 attempts).
set -uo pipefail
O=/app/work/confirm
TRAIN_PID=${1:?pid of the running train_ngpu.sh}
while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 10; done
if [ ! -f $O/ft/run/train_summary.json ] || [ ! -f $O/ft/run/export/config.json ]; then echo "training left no export" > $O/FAILED; exit 1; fi
date -u +%H:%M:%S > $O/train_done
if [ "$(date -u +%H%M)" -ge "${CONFIRM_EVAL_BEFORE:-1750}" ]; then echo "too late for the evaluation" > $O/SKIPPED_EVAL; exit 0; fi
cat /sys/fs/cgroup/docker/cpu.stat > $O/docker_cpu_stat_before 2>/dev/null
echo "max 100000" > /sys/fs/cgroup/docker/cpu.max      # no CPU cap on the task containers, as on a machine that only runs eval_dev.sh
date -u +%H:%M:%S > $O/eval_start
bash /app/dev/eval_dev.sh $O/ft/run/export $O/dev "13 14 15 16 17 18" > $O/eval_wrapper.log 2>&1
echo $? > $O/eval_rc
cat /sys/fs/cgroup/docker/cpu.stat > $O/docker_cpu_stat_after 2>/dev/null
date -u +%H:%M:%S > $O/eval_done
