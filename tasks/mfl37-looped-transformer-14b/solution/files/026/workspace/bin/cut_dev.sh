#!/bin/bash
# Cut the epoch-1 dev read when the pause's main line is finished: stop phase 1, force-answer what is done, free GPUs 4-7.
cd /workspace
P=/workspace/logs/pause1; E=/workspace/eval/e1_deep
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
while ! grep -q "native stopped" $P/pause.log; do
  [ -f $E/GRADE.json ] && { ts "dev read finished by itself"; exit 0; }
  sleep 1
done
if [ -f $P/DEEP_DONE ]; then ts "deep side already done"; exit 0; fi
PID=$(pgrep -f "[f]ast_eval.py --model /dev/shm/unroll_e1" | head -1)
ts "cutting phase 1 (pid $PID) at $(wc -l < $E/phase1.jsonl) rows"
[ -n "$PID" ] && kill -9 $PID
sleep 1
python3 - <<'PY'
import json
E='/workspace/eval/e1_deep'
done=set()
for l in open(E+'/phase1.jsonl'):
    try: done.add(json.loads(l)['key'])
    except Exception: pass
items=[json.loads(l) for l in open('/opt/data/dev/DEV_SET_QWEN.jsonl') if l.strip()]
miss=[r['key'] for r in items if r['key']+'#0' not in done]
with open(E+'/phase1.jsonl','a') as f:
    for k in miss: f.write(json.dumps({'key':k+'#0','item':k,'draw':0,'error':'cut at pause end'})+'\n')
json.dump(miss,open(E+'/cut_missing.json','w'))
print('done',len(done),'missing',len(miss))
PY
PYTHONPATH=/opt/math-parser nohup python3 bin/fast_eval.py --model /dev/shm/unroll_e1 --out $E --label e1_deep --ports 8710,8711,8712,8713 --samples 1 --per-server 24 > $P/dev_deep_cut.log 2>&1 &
for i in $(seq 240); do grep -q "phase2: finished" $P/dev_deep_cut.log && break; sleep 1; done
ts "phase 2 done: $(grep 'phase2' $P/dev_deep_cut.log | tail -1)"
for pid in $(pgrep -f "[a]pi_server --model /dev/shm/unroll_e1"); do kill -TERM -- -$pid 2>/dev/null; done
sleep 4
for pid in $(pgrep -f "[a]pi_server --model /dev/shm/unroll_e1"); do kill -KILL -- -$pid 2>/dev/null; done
ts "servers stopped"
