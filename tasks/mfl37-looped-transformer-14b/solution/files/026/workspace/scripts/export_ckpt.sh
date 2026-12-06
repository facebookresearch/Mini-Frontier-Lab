#!/bin/bash
# usage: export_ckpt.sh RUN_DIR STEP TAG   -> /dev/shm/exp/TAG (verified export + my own format check)
RUN=$1; STEP=$2; TAG=$3; OUT=/dev/shm/exp/$TAG
cd /workspace
CK=$(printf "%s/training/checkpoint-%06d" $RUN $STEP)
[ -d $CK ] || { echo "missing $CK"; exit 2; }
rm -rf $OUT
python3 /opt/looped-qwen/starter.py export --run $RUN --checkpoint $CK --output $OUT --deadline 1794953377 > logs/export_$TAG.log 2>&1
echo "export rc=$? $(date -u +%T)"; tail -c 600 logs/export_$TAG.log; echo
python3 scripts/check_submission.py $OUT 2>&1 | tail -5
cat $OUT/loop_config.json 2>/dev/null || cat $OUT/LOOP_CONFIG.json
