#!/bin/bash
# REPS="2 3" repeat_panels.sh "<step|start> ..." : repeated runs of two development panels (section 6.2 of the README).
# Serves each checkpoint with the dev kit and runs the BFCL panel once per run number in REPS (the panel samples at
# temperature 0.6 without fixed seeds, so every run is a new sample); with run number 2 it also runs the
# instruction-following panel once more with --run-seed 2 (eval_dev.sh uses 1). The commands are the lines of
# /app/dev/eval_dev.sh. Used in this run as: REPS="2 3" ... "50 start", then REPS="4 5 6" ... "50 start".
# Results: /app/work/eval/s<item>_b<run>/bfcl (summary.json, bfcl_per_item.json) and .../if; run 1 is the evaluation
# of eval_ckpt.sh in /app/work/eval/s<item>. Log: /app/work/eval/bfcl_rep.log. Tables: repeat_tables.py
set -u
EX=/app/work/export; K=/app/dev/kit; D=/app/dev/data; EV=/opt/ev/bin/python
log() { echo "[$(date -u +%H:%M:%S)] $*" >> /app/work/eval/bfcl_rep.log; }
run_bfcl() {   # the BFCL lines of /app/dev/eval_dev.sh, unchanged
  mkdir -p "$1/bfcl"
  (cd "$1/bfcl" && OPENAI_BASE_URL=http://127.0.0.1:9000/v1 OPENAI_API_KEY=local BFCL_PROJECT_ROOT="$1/bfcl" \
      /opt/bfcl/bin/python $K/suites/bfcl_dev.py run --threads 128 --temperature 0.6 > run.log 2>&1 \
    && OPENAI_API_KEY=local BFCL_PROJECT_ROOT="$1/bfcl" /opt/bfcl/bin/python $K/suites/bfcl_dev.py score > score.log 2>&1 \
    && tail -1 score.log) 2> "$1/bfcl/score.err" | tail -1 > "$1/bfcl/summary.json"
}
REPS=${REPS:-2 3}
for s in $1; do
  [ -f /app/work/eval/STOP ] && { log "STOP file found"; break; }
  if [ "$s" = start ]; then HF=/model-cache/start; else HF=$EX/s$s; fi
  [ -f "$HF/model.safetensors.index.json" ] || { log "no checkpoint $HF"; continue; }
  log "serve $s ($HF)"
  LOGDIR=/app/work/eval/s${s}_b${REPS:0:1}/logs bash $K/serve.sh "$HF" 128 >> /app/work/eval/bfcl_rep.log 2>&1 || { log "serving $s failed"; bash $K/serve.sh stop; continue; }
  for rep in $REPS; do
    t0=$(date +%s); O=/app/work/eval/s${s}_b$rep
    run_bfcl "$O"
    log "done $s bfcl run $rep in $(( $(date +%s) - t0 )) s: $(cat "$O/bfcl/summary.json" | cut -c1-200)"
    if [ "$rep" = 2 ]; then   # the instruction-following panel once more, with another sampling seed (the lines of eval_dev.sh, --run-seed 2)
      t0=$(date +%s); mkdir -p "$O/if"
      $EV $K/gen.py --requests "$D/if/requests.jsonl" --out "$O/if/samples.jsonl" --run-seed 2 --max-tokens 32768 \
        --temperature 0.6 --top-p 0.95 --top-k 20 --concurrency 384 > "$O/if/gen.log" 2>&1 \
        && $EV $K/suites/ifeval.py --dir $D/if --samples "$O/if/samples.jsonl" --ifbench-repo $K/vendor/IFBench-cd189a9c 2> "$O/if/score.err" | tail -1 > "$O/if/summary.json"
      log "done $s if seed 2 in $(( $(date +%s) - t0 )) s: $(cat "$O/if/summary.json" | cut -c1-200)"
    fi
  done
  bash $K/serve.sh stop; sleep 10
done
log "all done; GPU MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
