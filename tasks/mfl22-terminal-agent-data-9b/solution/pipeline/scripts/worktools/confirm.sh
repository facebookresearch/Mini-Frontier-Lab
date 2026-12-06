#!/bin/bash
# Work tool, informational only (started after the delivered file was chosen and installed; it changes nothing):
# the fixed recipe on the delivered file with all 8 GPUs (train_ngpu.sh = the two commands of /app/sft/train.sh;
# WAIT_FREE lets the CPU-only render overlap with the end of round 2), then the development tasks with fresh
# seeds on 8 replicas.  Evaluation only: nothing here is read by the data-building scripts.
set -uo pipefail
O=/app/work/confirm
S=/app/submission/recipe/scripts
mkdir -p $O
sha256sum /app/submission/sft.jsonl > $O/data_sha256
date -u +%H:%M:%S > $O/train_start
WAIT_FREE=1 bash $S/train_ngpu.sh /app/submission/sft.jsonl $O/ft 0,1,2,3,4,5,6,7 > $O/train_wrapper.log 2>&1 || { echo failed > $O/FAILED; exit 1; }
date -u +%H:%M:%S > $O/train_done
if [ "$(date -u +%H%M)" -ge "${CONFIRM_EVAL_BEFORE:-1810}" ]; then echo "too late for the evaluation" > $O/SKIPPED_EVAL; exit 0; fi
date -u +%H:%M:%S > $O/eval_start
EVAL_WORKERS=40 bash $S/eval_student.sh $O/ft/run/export $O/dev "0 1 2 3 4 5 6 7" "13 14 15 16 17 18" > $O/eval_wrapper.log 2>&1
date -u +%H:%M:%S > $O/eval_done
