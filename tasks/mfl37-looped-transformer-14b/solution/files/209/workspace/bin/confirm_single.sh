#!/bin/bash
# Only when the deep-path rule has triggered: confirm that the forced single pass is not worse at the alt temperature.
# Stops every unrolled server, serves the final weights natively on all 8 GPUs, then
#   alt : single pass at temperature TA, NSA draws (ports 8811-8815)  -> eval/final/single_alt
#   base: single pass at 0.6, extended from 2 to NSB draws (ports 8816-8818) -> eval/final/single
# Cut at CUT2 (unix seconds); complete draws only are compared (bin/ablate_report.py).  Leaves the native servers up.
cd /workspace; source notes/clock.env
TA=${TA:-0.8}; NSA=${NSA:-4}; NSB=${NSB:-4}
E=${E:-/workspace/eval/final}; L=${L:-/workspace/logs/final}
CUT2=${CUT2:-$(( $(date +%s) + 1500 ))}
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
if [ -z "$NOSERVE" ]; then
  HF=$(python3 -c "import json; print(json.load(open('/workspace/runs/B/training/FINAL_CHECKPOINT.json'))['path'])")/hf
  python3 bin/stop_servers.py $L/deep $L/deep2 $L/native $L/ref_e1_single $L/ref_e1_deep > /dev/null 2>&1
  for i in $(seq 150); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = "0" ] && break; sleep 2; done
  nohup python3 bin/serve.py $HF $L/native8 0,1,2,3,4,5,6,7 8811 16974 64 > $L/serve_native8.log 2>&1 &
  SV=$!
  while [ ! -f $L/native8/READY ]; do kill -0 $SV 2>/dev/null || { ts "native servers failed"; exit 1; }; sleep 2; done
  ts "native servers ready"
else
  HF=$TOKM
fi
mkdir -p $E/single_x2; cp $E/single/GRADE.json $E/single/per_draw_cap16384.json $E/single/per_item_cap16384.json $E/single_x2/ 2>/dev/null
FE="python3 bin/fast_eval.py --model $HF --per-server 20 --draw-major"
PA=${PA:-8811,8812,8813,8814,8815}; PB=${PB:-8816,8817,8818}
( PYTHONPATH=/opt/math-parser $FE --out $E/single_alt --label single_alt --ports $PA --samples $NSA --temperature $TA > $L/eval_single_alt.log 2>&1 & echo $! > $L/cs_alt.pid; wait $! ) &
JA=$!
( PYTHONPATH=/opt/math-parser $FE --out $E/single --label single --ports $PB --samples $NSB > $L/eval_single_more.log 2>&1 & echo $! > $L/cs_base.pid; wait $! ) &
JB=$!
while kill -0 $JA 2>/dev/null || kill -0 $JB 2>/dev/null; do [ $(date +%s) -ge $CUT2 ] && break; sleep 5; done
cut_arm() {  # subshell pid, pid file, out dir, samples, label, ports, extra args
  local J=$1 PF=$2 D=$3 N=$4 LB=$5 PORTS=$6; shift 6
  kill -0 $J 2>/dev/null || return 0
  kill -9 $J 2>/dev/null; [ -f $PF ] && kill -9 $(cat $PF) 2>/dev/null; sleep 1
  [ -f $D/phase1.jsonl ] || return 0
  python3 - $D $N <<'PY'
import json, sys
D, N = sys.argv[1], int(sys.argv[2])
done = set()
for l in open(D + '/phase1.jsonl'):
    try: done.add(json.loads(l)['key'])
    except Exception: pass
items = [json.loads(l)['key'] for l in open('/opt/data/dev/DEV_SET_QWEN.jsonl') if l.strip()]
miss = [(it, k) for k in range(N) for it in items if f'{it}#{k}' not in done]
with open(D + '/phase1.jsonl', 'a') as f:
    for it, k in miss: f.write(json.dumps({'key': f'{it}#{k}', 'item': it, 'draw': k, 'error': 'cut at the confirmation time limit'}) + '\n')
print('cut: finished draws', len(done), 'missing', len(miss))
PY
  PYTHONPATH=/opt/math-parser timeout 600 $FE --out $D --label $LB --ports $PORTS --samples $N "$@" > $L/eval_${LB}_cut.log 2>&1
  ts "$LB: cut, forced answers and grading done (exit $?)"
}
cut_arm $JA $L/cs_alt.pid $E/single_alt $NSA single_alt $PA --temperature $TA &
C1=$!
cut_arm $JB $L/cs_base.pid $E/single $NSB single $PB &
C2=$!
wait $C1 $C2
ts "single-pass confirmation finished"
python3 bin/ablate_report.py $E/single $E/single_alt > $L/confirm_single_report.txt 2>&1
tail -5 $L/confirm_single_report.txt
touch $L/CONFIRM_DONE
