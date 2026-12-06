#!/bin/bash
# Isolated logit-scale ablation of the final model on the fast (unrolled) dev path.  Never touches /workspace/submission.
#   base arm: the delivered weights at the grader's temperature 0.6; draws 3..NB-1 are added to $E/deep on three more
#             unrolled servers (GPUs 0-2, ports 8800-8802).
#   alt arm : the same weights sampled at temperature TA (identical to multiplying the final-norm gain by 0.6/TA):
#             first the held-out science probe at TA, then NA dev draws, on the five lane-D servers (GPUs 3-7).
# Both arms are cut at CUT (unix seconds, default 05:10 UTC) if still running; bin/ablate_report.py compares complete draws only.
# usage: ablate.sh        (env: TA NB NA CUT LATEST; test mode: NOSERVE=1 E=.. L=.. MARK=.. PA=.. PB=.. TOKM=..)
cd /workspace; source notes/clock.env
TA=${TA:-0.8}; NB=${NB:-8}; NA=${NA:-8}
E=${E:-/workspace/eval/final}; L=${L:-/workspace/logs/final}; U=${U:-/dev/shm/unroll_final}
MARK=${MARK:-/workspace/logs/endgame2.log}
PA=${PA:-8803,8804,8805,8806,8807}; PB=${PB:-8800,8801,8802}; PS=${PS:-13}
CUT=${CUT:-$((DEADLINE - 13500))}; LATEST=${LATEST:-$((DEADLINE - 16200))}
SET=${SET:-/opt/data/dev/DEV_SET_QWEN.jsonl}; TOKM=${TOKM:-$U}
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
now() { date +%s; }
while ! grep -q "endgame evals finished" $MARK 2>/dev/null; do
  [ $(now) -gt $LATEST ] && { ts "endgame not finished by the latest ablation start; no ablation"; exit 2; }
  sleep 5
done
[ -f $E/deep/GRADE.json ] || { ts "no deep read; no ablation"; exit 1; }
[ $(now) -gt $LATEST ] && { ts "too late for the ablation"; exit 2; }
ts "ablation start: base T 0.6 up to $NB draws, alt T $TA $NA draws, cut at $(date -u -d @$CUT +%H:%M:%S)"
mkdir -p $E/deep_x3; cp $E/deep/GRADE.json $E/deep/per_draw_cap16384.json $E/deep/per_item_cap16384.json $E/deep_x3/
rm -f $L/abl_alt.pid $L/abl_base.pid $L/abl_probe.pid $L/ABLATION_DONE
if [ -z "$NOSERVE" ]; then
  [ -f $L/calib.pid ] && { kill -TERM $(cat $L/calib.pid) 2>/dev/null; sleep 3; }
  python3 bin/stop_servers.py $L/native $L/ref_e1_single $L/ref_e1_deep > /dev/null 2>&1
  for i in $(seq 90); do
    [ "$(nvidia-smi -i 0,1,2 --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = "0" ] && break; sleep 2
  done
  nohup python3 bin/serve.py $U $L/deep2 0,1,2 8800 16974 64 > $L/serve_deep2.log 2>&1 &
  SV=$!
fi
FE="python3 bin/fast_eval.py --model $TOKM --per-server $PS --draw-major --set $SET"
# ---- alt arm
(
  python3 bin/gen_sci_qa.py --out $E/probe_deep_alt.jsonl --ports $PA --n ${NPROBE:-2894} --holdout --conc 64 --formats simple:2,instr:1,plain:1 --temperature $TA --time-limit 480 > $L/probe_deep_alt.log 2>&1 &
  echo $! > $L/abl_probe.pid; wait $!; rm -f $L/abl_probe.pid
  ts "alt probe done: $(tail -1 $L/probe_deep_alt.log | cut -c1-120)"
  PYTHONPATH=/opt/math-parser $FE --out $E/deep_alt --label deep_alt --ports $PA --samples $NA --temperature $TA > $L/eval_deep_alt.log 2>&1 &
  echo $! > $L/abl_alt.pid; wait $!
  ts "alt arm finished by itself"
) &
JA=$!
# ---- base arm
(
  if [ -z "$NOSERVE" ]; then
    while [ ! -f $L/deep2/READY ]; do kill -0 $SV 2>/dev/null || { ts "extra unrolled servers failed"; exit 1; }; sleep 2; done
    ts "extra unrolled servers ready"
  fi
  PYTHONPATH=/opt/math-parser $FE --out $E/deep --label deep --ports $PB --samples $NB > $L/eval_deep_more.log 2>&1 &
  echo $! > $L/abl_base.pid; wait $!
  ts "base arm finished by itself"
) &
JB=$!
while kill -0 $JA 2>/dev/null || kill -0 $JB 2>/dev/null; do
  [ $(now) -ge $CUT ] && break
  sleep 5
done
cut_arm() {  # subshell pid, pid file, out dir, samples, label, ports, extra fast_eval args
  local J=$1 PF=$2 D=$3 N=$4 LB=$5 PORTS=$6; shift 6
  kill -0 $J 2>/dev/null || return 0
  kill -9 $J 2>/dev/null
  [ -f $L/abl_probe.pid ] && [ "$LB" = "deep_alt" ] && kill -9 $(cat $L/abl_probe.pid) 2>/dev/null
  [ -f $PF ] && kill -9 $(cat $PF) 2>/dev/null
  sleep 1
  [ -f $D/phase1.jsonl ] || { ts "$LB: cut before any draw"; return 0; }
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
    for it, k in miss: f.write(json.dumps({'key': f'{it}#{k}', 'item': it, 'draw': k, 'error': 'cut at the ablation time limit'}) + '\n')
json.dump([f'{it}#{k}' for it, k in miss], open(D + '/cut_missing.json', 'w'))
print('cut: finished draws', len(done), 'missing', len(miss), 'complete draw indices', sum(all(f'{it}#{k}' in done for it in items) for k in range(N)))
PY
  PYTHONPATH=/opt/math-parser timeout 900 $FE --out $D --label $LB --ports $PORTS --samples $N "$@" > $L/eval_${LB}_cut.log 2>&1
  ts "$LB: cut, forced answers and grading done (exit $?)"
}
cut_arm $JA $L/abl_alt.pid $E/deep_alt $NA deep_alt $PA --temperature $TA &
C1=$!
cut_arm $JB $L/abl_base.pid $E/deep $NB deep $PB &
C2=$!
wait $C1 $C2
ts "ablation arms finished"
python3 bin/ablate_report.py $E/deep $E/deep_alt 16384 $SET > $L/ablation_report.txt 2>&1
tail -5 $L/ablation_report.txt
[ -s $E/probe_deep.jsonl ] && [ -s $E/probe_deep_alt.jsonl ] && python3 bin/probe_compare.py $E/probe_deep.jsonl $E/probe_deep_alt.jsonl 2>&1 | grep -v -i warn > $L/ablation_probe.txt
cat $L/ablation_probe.txt 2>/dev/null
touch $L/ABLATION_DONE
