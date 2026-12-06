#!/bin/bash
# Bound the epoch-1 pool read on GPUs 4-7: if it has not finished LIMIT seconds after the unroll, stop phase 1,
# force-answer what is done, grade, free the GPUs.  (Normally the 120 draws finish by themselves.)
cd /workspace
P=/workspace/logs/pause1; E=/workspace/eval/e1_onp; LIMIT=${1:-1080}
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
while [ ! -f $P/UNROLLED_AT ]; do sleep 2; done
T0=$(cat $P/UNROLLED_AT)
while [ $(( $(date +%s) - T0 )) -lt $LIMIT ]; do
  [ -f $E/GRADE.json ] && { ts "pool read finished by itself"; exit 0; }
  [ -f $P/DEEP_DONE ] && { ts "deep side done"; exit 0; }
  sleep 2
done
PID=$(pgrep -f "[f]ast_eval.py --model /dev/shm/unroll_e1" | head -1)
ts "cutting phase 1 (pid $PID) at $(wc -l < $E/phase1.jsonl) rows"
[ -n "$PID" ] && kill -9 $PID
sleep 1
python3 - <<'PY'
import json
E='/workspace/eval/e1_onp'
done=set()
for l in open(E+'/phase1.jsonl'):
    try: done.add(json.loads(l)['key'])
    except Exception: pass
items=[json.loads(l) for l in open('/workspace/gen/onp/diag_set.jsonl') if l.strip()][:120]
miss=[r['key'] for r in items if r['key']+'#0' not in done]
with open(E+'/phase1.jsonl','a') as f:
    for k in miss: f.write(json.dumps({'key':k+'#0','item':k,'draw':0,'error':'cut at pause end'})+'\n')
json.dump(miss,open(E+'/cut_missing.json','w'))
print('done',len(done),'missing',len(miss))
PY
PYTHONPATH=/opt/math-parser nohup python3 bin/fast_eval.py --model /dev/shm/unroll_e1 --out $E --label e1_onp --ports 8710,8711,8712,8713 --samples 1 --per-server 30 --set /workspace/gen/onp/diag_set.jsonl --limit 120 > $P/dev_deep_cut.log 2>&1 &
for i in $(seq 240); do grep -q "phase2: finished" $P/dev_deep_cut.log && break; sleep 1; done
ts "phase 2 done: $(grep 'phase2' $P/dev_deep_cut.log | tail -1)"
sleep 20
for pid in $(pgrep -f "[a]pi_server --model /dev/shm/unroll_e1"); do kill -TERM -- -$pid 2>/dev/null; done
sleep 4
for pid in $(pgrep -f "[a]pi_server --model /dev/shm/unroll_e1"); do kill -KILL -- -$pid 2>/dev/null; done
ts "servers stopped"
