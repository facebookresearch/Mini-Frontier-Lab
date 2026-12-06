#!/bin/bash
# Second wave of the epoch-1 pool read on GPUs 4-7 (120 further unseen pool problems) while the pause's main line is still running.
# Phase 1 is bounded: PHASE1_SECONDS after the servers are up; then forced answers for what is done, grading, GPUs freed.
cd /workspace
P=/workspace/logs/pause1; E=/workspace/eval/e1_onp2; SET=/workspace/gen/onp/diag_set2.jsonl; S=/workspace/gen/stageB
LATEST_START=${1:-0}; PHASE1_SECONDS=${2:-450}
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
while [ ! -f $P/DEEP_DONE ]; do sleep 1; done
[ -f $P/PAUSE_DONE ] && { ts "pause already over - no wave 2"; exit 0; }
[ "$LATEST_START" != "0" ] && [ "$(date +%s)" -gt "$LATEST_START" ] && { ts "too late - no wave 2"; exit 0; }
touch $S/HOLD
ts "wave 2 start"
mkdir -p $E
nohup python3 bin/fast_eval.py --model /dev/shm/unroll_e1 --out $E --label e1_onp2 --gpus 4,5,6,7 --port0 8710 --samples 1 --per-server 30 --set $SET > $P/wave2.log 2>&1 &
FE=$!
T0=""
while kill -0 $FE 2>/dev/null; do
  if [ -z "$T0" ] && grep -q "phase1:" $P/wave2.log 2>/dev/null; then T0=$(date +%s); ts "servers up"; fi
  if [ -n "$T0" ] && [ $(( $(date +%s) - T0 )) -ge $PHASE1_SECONDS ] && ! grep -q "phase2" $P/wave2.log; then break; fi
  sleep 1
done
if kill -0 $FE 2>/dev/null; then
  ts "cutting wave 2 phase 1 at $(wc -l < $E/phase1.jsonl 2>/dev/null) rows"
  kill -9 $FE; sleep 1
  if [ -s $E/phase1.jsonl ]; then
    python3 - <<'PY'
import json
E='/workspace/eval/e1_onp2'
done=set()
for l in open(E+'/phase1.jsonl'):
    try: done.add(json.loads(l)['key'])
    except Exception: pass
items=[json.loads(l) for l in open('/workspace/gen/onp/diag_set2.jsonl') if l.strip()]
miss=[r['key'] for r in items if r['key']+'#0' not in done]
with open(E+'/phase1.jsonl','a') as f:
    for k in miss: f.write(json.dumps({'key':k+'#0','item':k,'draw':0,'error':'cut at pause end'})+'\n')
json.dump(miss,open(E+'/cut_missing.json','w'))
print('done',len(done),'missing',len(miss))
PY
    PYTHONPATH=/opt/math-parser timeout 240 python3 bin/fast_eval.py --model /dev/shm/unroll_e1 --out $E --label e1_onp2 --ports 8710,8711,8712,8713 --samples 1 --per-server 30 --set $SET > $P/wave2_cut.log 2>&1
    ts "cut run exit $?"
  fi
  for pid in $(pgrep -f "[a]pi_server --model /dev/shm/unroll_e1"); do kill -TERM -- -$pid 2>/dev/null; done
  sleep 4
  for pid in $(pgrep -f "[a]pi_server --model /dev/shm/unroll_e1"); do kill -KILL -- -$pid 2>/dev/null; done
fi
rm -f $S/HOLD
ts "wave 2 done"
