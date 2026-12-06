#!/bin/bash
# repeat_seed2.sh "<step|start> ..." : the math, LiveCodeBench and MMLU-Pro development panels once more with
# --run-seed 2 (eval_dev.sh uses 1), the three panels at the same time (section 6.2 of the README). Serves each
# checkpoint with the dev kit; the commands are the lines of /app/dev/eval_dev.sh. Used in this run as
# repeat_seed2.sh "50 start". (In this run the script first had no math panel; it was stopped and continued by a
# second script that added it, so step 50's math job started about 6 minutes after its two other jobs, on the same server.
# The commands and the results directories are the ones below.)
# Results: /app/work/eval/s<item>_s2/<panel> (samples.jsonl, samples.score.json, summary.json); seed 1 is the
# evaluation of eval_ckpt.sh in /app/work/eval/s<item>. Log: /app/work/eval/seed2.log. Tables: repeat_tables.py
set -u
EX=/app/work/export; K=/app/dev/kit; D=/app/dev/data; EV=/opt/ev/bin/python
log() { echo "[$(date -u +%H:%M:%S)] $*" >> /app/work/eval/seed2.log; }
gen() {   # gen <out dir> <panel>
  mkdir -p "$1/$2"
  $EV $K/gen.py --requests "$D/$2/requests.jsonl" --out "$1/$2/samples.jsonl" --run-seed 2 --max-tokens 32768 \
    --temperature 0.6 --top-p 0.95 --top-k 20 --concurrency 384 > "$1/$2/gen.log" 2>&1
}
panel() {   # panel <out dir> <item> <panel>
  local t0; t0=$(date +%s)
  case $3 in
    math) gen "$1" math && $EV $K/suites/math_score.py --dir $D/math --samples "$1/math/samples.jsonl" 2> "$1/math/score.err" | tail -1 > "$1/math/summary.json" ;;
    lcb) gen "$1" lcb && $EV $K/suites/lcb.py --dir $D/lcb --samples "$1/lcb/samples.jsonl" --lcb-repo $K/vendor/LiveCodeBench-28fef95e --procs 40 2> "$1/lcb/score.err" | tail -1 > "$1/lcb/summary.json" ;;
    mmlupro) gen "$1" mmlupro && $EV $K/suites/mmlupro.py --dir $D/mmlupro --samples "$1/mmlupro/samples.jsonl" 2> "$1/mmlupro/score.err" | tail -1 > "$1/mmlupro/summary.json" ;;
  esac
  log "done $2 $3 seed 2 in $(( $(date +%s) - t0 )) s: $(cut -c1-200 "$1/$3/summary.json")"
}
for s in $1; do
  [ -f /app/work/eval/STOP ] && { log "STOP file found"; break; }
  if [ "$s" = start ]; then HF=/model-cache/start; else HF=$EX/s$s; fi
  [ -f "$HF/model.safetensors.index.json" ] || { log "no checkpoint $HF"; continue; }
  O=/app/work/eval/s${s}_s2; mkdir -p "$O"
  log "serve $s ($HF)"
  if LOGDIR=$O/logs bash $K/serve.sh "$HF" 128 >> /app/work/eval/seed2.log 2>&1; then
    for p in math lcb mmlupro; do panel "$O" "$s" $p & done
    wait
  else
    log "serving $s failed"
  fi
  bash $K/serve.sh stop; sleep 10
done
log "all done; GPU MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
