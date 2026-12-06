#!/bin/bash
# Loop stage setup: the stage task's init command, run online before the agent's clock (tools/build_stage.py puts this
# kit in the image at /opt/loop/ and writes /opt/loop/stage.json).
#   1. the source task's own staging (GPU check, data, teachers), as build_stage.py adapted it for the loop;
#   2. the stage's input into /app/loop/in/: `mfl chain` has put the previous stage's hand-off there; another runner
#      can give the previous stage's archive (LOOP_IN_URL, LOOP_IN_SHA256, LOOP_IN_BYTES, LOOP_IN_FROM) or the stage-1
#      fallback model (LOOP_IN_HF) as variables; stage 1 has no input;
#   3. the loop's data shelf (shelf/stage_shelf.sh <stage>, when the shelf is in the image);
#   4. /app/loop/: the notes and data-manifest templates, and the empty /app/loop/out/ the next stage receives.
# Any failure is an infrastructure error (the trial ends before the clock, and the stage can be started again).
set -euo pipefail
mkdir -p /var/log/loop /app/loop/in /app/loop/out/checkpoint /app/loop/out/extra
log() { echo "[loop-setup $(date -u +%H:%M:%S)] $*"; }
field() { python3 -c "import json, sys; print(json.load(open('/opt/loop/stage.json')).get(sys.argv[1], ''))" "$1"; }
stage=$(field id)
gpus=$(field gpus)
t0=$(date +%s)

# A smoke test of stage 1 (LOOP_SMOKE_SHARDS, set on the launching machine) stages only the first N of the 988 training
# shards.
if [ -n "${LOOP_SMOKE_SHARDS:-}" ] && [ -f /opt/rsi/SHARDS_PIN.json ]; then
  python3 - "$LOOP_SMOKE_SHARDS" <<'PY'
import json, sys
pin = json.load(open("/opt/rsi/SHARDS_PIN.json"))
pin["files"] = dict(sorted(pin["files"].items())[: int(sys.argv[1])])
json.dump(pin, open("/tmp/loop_shards_pin.json", "w"))
PY
  export LOOP_SHARDS_PIN=/tmp/loop_shards_pin.json
  log "smoke test: staging only the first $LOOP_SMOKE_SHARDS training shards"
fi

if [ -f /opt/rsi/stage_inputs.sh ]; then
  log "stage $stage: the source task's staging (/opt/rsi/stage_inputs.sh), expecting $gpus GPUs"
  # The loop asks for H200; the check accepts H100 too, so a run on either type is recorded rather than refused.
  RSI_EXPECT_GPUS="$gpus" RSI_GPU_TYPES="${LOOP_GPU_TYPES_CHECK:-H100,H200}" RSI_GPU_CLASS=auto \
    bash /opt/rsi/stage_inputs.sh
fi
t1=$(date +%s)

log "stage $stage: input"
python3 /opt/loop/fetch_input.py --dest /app/loop/in
# The source task's tools look for their start model at fixed paths: point those at the incoming checkpoint.
for link in $(python3 -c "import json; print(' '.join(json.load(open('/opt/loop/stage.json')).get('start_model_links', [])))"); do
  if [ -e "$link" ] && [ ! -L "$link" ]; then log "$link exists; not linking it"; continue; fi
  mkdir -p "$(dirname "$link")" && ln -sfn /app/loop/in/checkpoint "$link" && log "$link -> /app/loop/in/checkpoint"
done
t2=$(date +%s)

if [ -f /opt/loop/shelf/stage_shelf.sh ]; then
  log "stage $stage: data shelf (/opt/loop/shelf/stage_shelf.sh $stage)"
  bash /opt/loop/shelf/stage_shelf.sh "$stage"
  shelf=staged
else
  log "stage $stage: no data shelf in this image (hard_rsi_full_loop/shelf/ was not there when it was built)"
  shelf=absent
fi
t3=$(date +%s)

cp /opt/loop/NOTES_TEMPLATE.md /opt/loop/DATA_MANIFEST_TEMPLATE.json /app/loop/
printf '{"stage": "%s", "source_staging_sec": %d, "input_sec": %d, "shelf": "%s", "shelf_sec": %d, "finished_at": "%s"}\n' \
  "$stage" $((t1 - t0)) $((t2 - t1)) "$shelf" $((t3 - t2)) "$(date -u +%FT%TZ)" | tee /var/log/loop/setup.json
df -h /app | tail -1
log "stage $stage: ready"
