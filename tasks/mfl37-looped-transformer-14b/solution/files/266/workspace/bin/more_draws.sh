#!/bin/bash
# Information only (never touches /workspace/submission): extend one fast-path dev arm to N draws, with a time cut.
# usage: more_draws.sh <served folder> <out dir> <label> <gpus csv> <port0> <samples> <per-server> [temperature]
#   env: CUTM=<unix seconds> (default DEADLINE-2400, never later than DEADLINE-1800); test mode: NOSERVE=1 PORTS= TOKM= L=
cd /workspace; source notes/clock.env
M=$1; D=$2; LB=$3; GPUS=$4; PORT0=$5; N=$6; PS=$7; T=$8
L=${L:-/workspace/logs/final}; SET=${SET:-/opt/data/dev/DEV_SET_QWEN.jsonl}; TOKM=${TOKM:-$M}
HARD=$((DEADLINE - 1800)); CUTM=${CUTM:-$((DEADLINE - 2400))}; [ $CUTM -gt $HARD ] && CUTM=$HARD
SD=$L/more_$LB
ts() { echo "[$(date -u +%H:%M:%S)] $LB: $*"; }
now() { date +%s; }
[ $(now) -gt $((CUTM - ${MINLEAD:-900})) ] && { ts "too close to the cut; not started"; exit 2; }
n=$(echo $GPUS | tr ',' '\n' | wc -l)
PORTS=${PORTS:-$(python3 -c "print(','.join(str($PORT0+i) for i in range($n)))")}
TA=""; [ -n "$T" ] && TA="--temperature $T"
ts "up to $N draws, cut at $(date -u -d @$CUTM +%H:%M:%S), ports $PORTS $TA"
if [ -z "$NOSERVE" ]; then
  [ "$(nvidia-smi -i $GPUS --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = "0" ] || { ts "GPUs busy; not started"; exit 1; }
  nohup python3 bin/serve.py $M $SD $GPUS $PORT0 16974 64 > $L/serve_more_$LB.log 2>&1 &
  SV=$!
  while [ ! -f $SD/READY ]; do
    kill -0 $SV 2>/dev/null || { ts "servers failed"; exit 1; }
    [ $(now) -gt $((CUTM - 600)) ] && { ts "servers not ready in time"; python3 bin/stop_servers.py $SD > /dev/null 2>&1; exit 1; }
    sleep 2
  done
  ts "servers ready"
fi
FE="python3 bin/fast_eval.py --model $TOKM --per-server $PS --draw-major --set $SET --out $D --label $LB --ports $PORTS --samples $N $TA"
PYTHONPATH=/opt/math-parser $FE > $L/eval_more_$LB.log 2>&1 &
J=$!
while kill -0 $J 2>/dev/null; do [ $(now) -ge $CUTM ] && break; sleep 5; done
if kill -0 $J 2>/dev/null; then
  kill -9 $J 2>/dev/null; sleep 1
  if [ -f $D/phase1.jsonl ]; then
    python3 - $D $N $SET <<'PY'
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
    PYTHONPATH=/opt/math-parser timeout 600 $FE > $L/eval_more_${LB}_cut.log 2>&1
    ts "cut; forced answers and grading done (exit $?)"
  else
    ts "cut before any draw"
  fi
else
  ts "finished by itself"
fi
[ -z "$NOSERVE" ] && { python3 bin/stop_servers.py $SD > /dev/null 2>&1; ts "servers stopped"; }
touch $L/MORE_${LB}_DONE
