#!/bin/bash
# Only when the pre-registered rule has triggered.  Final-norm gain x SCALE on the final checkpoint -> one lr 1e-12 update
# (so that the starter's export packages a genuine trainer checkpoint) -> weights compared -> starter export -> structural
# check -> export compared with the unscaled export (only model.norm.weight may differ) -> install -> smoke test.
# The unscaled export stays installed until the scaled one has passed every check; if the smoke test of the installed
# scaled folder fails, the unscaled export is installed again.   usage: apply_scale.sh <scale, e.g. 0.75>
cd /workspace; source notes/clock.env
S=$1; [ -n "$S" ] || { echo "usage: apply_scale.sh <scale>"; exit 2; }
TAG=final_s$(echo $S | tr -d .); RUN=/workspace/runs/B
L=/workspace/logs/final; E=/workspace/eval/final; LOCK=/workspace/.staging/install.lock; ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
python3 bin/stop_servers.py $L/native $L/native8 $L/deep $L/deep2 $L/ref_e1_single $L/ref_e1_deep > /dev/null 2>&1
for i in $(seq 150); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = "0" ] && break; sleep 2; done
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = "0" ] || { ts "GPUS NOT FREE"; exit 1; }
CK0=$(python3 -c "import json; print(json.load(open('$RUN/training/FINAL_CHECKPOINT.json'))['path'])")
mkdir -p scaled; rm -rf scaled/$TAG runs/M_$TAG exports/$TAG
python3 bin/scale_copy.py $CK0/hf scaled/$TAG $S || { ts "scale copy failed"; exit 1; }
ts "scaled copy written"
python3 bin/launch.py /workspace/runs/M_$TAG --epochs 1 --max-steps 1 --learning-rate 1e-12 --warmup-ratio 0 --band-start 12 --band-end 24 \
  --halt-weight 0 --continue-bias 4 --loop-threshold 0 --pack-tokens 16384 --pack-rows 24 --dev-rows 8 --skip-dev-nll \
  --init-weights /workspace/scaled/$TAG --self-rows /workspace/gen/stageB/pool_extra.jsonl > logs/micro_$TAG.log 2>&1
[ -f runs/M_$TAG/training/FINAL_CHECKPOINT.json ] || { ts "micro stage failed"; tail -5 logs/micro_$TAG.log; exit 1; }
CK=$(python3 -c "import json; print(json.load(open('/workspace/runs/M_$TAG/training/FINAL_CHECKPOINT.json'))['path'])")
ts "micro stage checkpoint $CK"
python3 bin/verify_scaled.py /workspace/scaled/$TAG $CK/hf 1.0 --loop --atol 1e-8 > $L/verify_micro_$TAG.log 2>&1 || { ts "weights changed in the micro stage - stopping"; cat $L/verify_micro_$TAG.log; exit 1; }
python3 bin/verify_scaled.py $CK0/hf $CK/hf $S --loop --atol 1e-8 > $L/verify_ckpt_$TAG.log 2>&1 || { ts "micro checkpoint is not final x scale - stopping"; cat $L/verify_ckpt_$TAG.log; exit 1; }
ts "micro checkpoint verified: $(cat $L/verify_ckpt_$TAG.log | cut -c1-200)"
python3 /opt/looped-qwen/starter.py export --run /workspace/runs/M_$TAG --checkpoint $CK --output /workspace/exports/$TAG --deadline $DEADLINE > $L/export_$TAG.log 2>&1
echo "export exit $?" >> $L/export_$TAG.log
python3 scripts/check_submission.py exports/$TAG > $L/check_$TAG.log 2>&1 || { ts "CHECK FAILED - scaled export not installed"; tail -3 $L/check_$TAG.log; exit 1; }
python3 bin/verify_scaled.py /workspace/exports/final_B /workspace/exports/$TAG $S --loop --atol 1e-8 > $L/verify_export_$TAG.log 2>&1 || { ts "scaled export differs from the unscaled export in more than the norm gain - not installed"; cat $L/verify_export_$TAG.log; exit 1; }
for f in loop_config.json DECLARED_STRUCTURE.json config.json; do cmp -s exports/final_B/$f exports/$TAG/$f || { ts "$f differs - not installed"; exit 1; }; done
flock $LOCK bash scripts/install_submission.sh /workspace/exports/$TAG > $L/install_$TAG.log 2>&1; echo "install exit $?" >> $L/install_$TAG.log
python3 scripts/check_submission.py /workspace/submission/model > $L/check_installed_$TAG.log 2>&1; echo "check exit $?" >> $L/check_installed_$TAG.log
ts "scaled export: $(tail -1 $L/install_$TAG.log) / $(tail -1 $L/check_installed_$TAG.log)"
ts "smoke test of the installed scaled folder"
bash bin/smoke_official.sh /workspace/submission/model $E/smoke_$TAG 4 > $L/smoke_$TAG.log 2>&1
RC=$?; ts "smoke test exit $RC"
if [ $RC -ne 0 ] || ! grep -q "check exit 0" $L/check_installed_$TAG.log; then
  ts "scaled folder failed after install - putting the unscaled export back"
  flock $LOCK bash scripts/install_submission.sh /workspace/exports/final_B > $L/reinstall_final_B.log 2>&1; ts "reinstall: $(tail -1 $L/reinstall_final_B.log)"
  exit 1
fi
touch $L/SCALED_INSTALLED; ts "scaled model installed"
