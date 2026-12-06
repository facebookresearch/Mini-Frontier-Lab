#!/bin/bash
# Information only (no decision attached, never touches /workspace/submission): one more temperature arm of the final
# model on the fast unrolled dev path, run in whatever time is left after the official evaluation.
# usage: info_arm.sh   (env: TI=1.0 NI=6 CUTI=<unix seconds> GPUS=0,..,7 PORT0=8820; test mode: NOSERVE=1 E= L= PORTS= TOKM=)
cd /workspace; source notes/clock.env
TI=${TI:-1.0}; NI=${NI:-6}; GPUS=${GPUS:-0,1,2,3,4,5,6,7}; PORT0=${PORT0:-8820}; PS=${PS:-13}
E=${E:-/workspace/eval/final}; L=${L:-/workspace/logs/final}; U=${U:-/dev/shm/unroll_final}; TOKM=${TOKM:-$U}
SET=${SET:-/opt/data/dev/DEV_SET_QWEN.jsonl}
HARD=$((DEADLINE - 1800))                       # nothing of this arm may run after 08:25 UTC
CUTI=${CUTI:-$((DEADLINE - 2400))}; [ $CUTI -gt $HARD ] && CUTI=$HARD
TAG=t$(echo $TI | tr -d .); D=$E/deep_$TAG; SD=$L/info_$TAG
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
now() { date +%s; }
[ $(now) -gt $((CUTI - 900)) ] && { ts "less than 15 minutes before the cut; no information arm"; exit 2; }
[ -f $E/deep/per_draw_cap16384.json ] || { ts "no base arm; nothing to compare with"; exit 1; }
n=$(echo $GPUS | tr ',' '\n' | wc -l)
PORTS=${PORTS:-$(python3 -c "print(','.join(str($PORT0+i) for i in range($n)))")}
ts "information arm: temperature $TI, $NI draws, cut at $(date -u -d @$CUTI +%H:%M:%S), ports $PORTS"
if [ -z "$NOSERVE" ]; then
  [ "$(nvidia-smi -i $GPUS --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = "0" ] || { ts "GPUs busy; no information arm"; exit 1; }
  nohup python3 bin/serve.py $U $SD $GPUS $PORT0 16974 64 > $L/serve_info_$TAG.log 2>&1 &
  SV=$!
  while [ ! -f $SD/READY ]; do
    kill -0 $SV 2>/dev/null || { ts "servers failed"; exit 1; }
    [ $(now) -gt $((CUTI - 600)) ] && { ts "servers not ready in time"; python3 bin/stop_servers.py $SD > /dev/null 2>&1; exit 1; }
    sleep 2
  done
  ts "servers ready"
fi
FE="python3 bin/fast_eval.py --model $TOKM --per-server $PS --draw-major --set $SET"
PYTHONPATH=/opt/math-parser $FE --out $D --label deep_$TAG --ports $PORTS --samples $NI --temperature $TI > $L/eval_deep_$TAG.log 2>&1 &
J=$!
while kill -0 $J 2>/dev/null; do [ $(now) -ge $CUTI ] && break; sleep 5; done
if kill -0 $J 2>/dev/null; then
  kill -9 $J 2>/dev/null; sleep 1
  if [ -f $D/phase1.jsonl ]; then
    python3 - $D $NI $SET <<'PY'
import json, sys
D, N, SET = sys.argv[1], int(sys.argv[2]), sys.argv[3]
done = set()
for l in open(D + '/phase1.jsonl'):
    try: done.add(json.loads(l)['key'])
    except Exception: pass
items = [json.loads(l)['key'] for l in open(SET) if l.strip()]
miss = [(it, k) for k in range(N) for it in items if f'{it}#{k}' not in done]
with open(D + '/phase1.jsonl', 'a') as f:
    for it, k in miss: f.write(json.dumps({'key': f'{it}#{k}', 'item': it, 'draw': k, 'error': 'cut at the time limit'}) + '\n')
json.dump([f'{it}#{k}' for it, k in miss], open(D + '/cut_missing.json', 'w'))
print('cut: finished draws', len(done), 'missing', len(miss), 'complete draw indices', sum(all(f'{it}#{k}' in done for it in items) for k in range(N)))
PY
    PYTHONPATH=/opt/math-parser timeout 600 $FE --out $D --label deep_$TAG --ports $PORTS --samples $NI --temperature $TI > $L/eval_deep_${TAG}_cut.log 2>&1
    ts "cut; forced answers and grading done (exit $?)"
  else
    ts "cut before any draw"
  fi
else
  ts "arm finished by itself"
fi
[ -z "$NOSERVE" ] && { python3 bin/stop_servers.py $SD > /dev/null 2>&1; ts "servers stopped"; }
[ -f $D/per_draw_cap16384.json ] && python3 bin/ablate_report.py $E/deep $D 16384 $SET > $L/info_report_$TAG.txt 2>&1 && tail -4 $L/info_report_$TAG.txt
touch $L/INFO_${TAG}_DONE
