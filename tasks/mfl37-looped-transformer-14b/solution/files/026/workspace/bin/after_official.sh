#!/bin/bash
# After the planned official evaluations (bin/finish2.sh, pid $1):
#  (1) harmful-request probe on GPUs 6,7 (final weights: single pass on 6, two passes/unrolled on 7; stock vLLM);
#  (2) two more forced-single-pass samples through the pinned class on GPUs 0-5 (a copy of the 1-sample run, extended to draws 1, 2).
# Nothing here touches /workspace/submission. Hard stop for everything at LIMIT (default 19:40:00 UTC).
cd /workspace; source notes/clock.env
L=/workspace/logs/final; E=/workspace/eval/final
LIMIT=${LIMIT:-$((DEADLINE-3960))}
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
gpus_free() { for i in $(seq 1 150); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = "0" ] && return 0; sleep 2; done; return 1; }
while kill -0 $1 2>/dev/null; do sleep 5; done
ts "finish2 gone"
[ -f /workspace/eval/official_adaptive/GRADE.json ] || { ts "no official adaptive result; stopping here"; exit 1; }
[ -f /workspace/eval/official_off/GRADE.json ] || { ts "no official off result; stopping here"; exit 1; }
gpus_free || { ts "GPUs not free; stopping here"; exit 1; }
[ $(date +%s) -gt $((LIMIT-2700)) ] && { ts "too late for extras"; exit 0; }
# (1) safety probe
(
  nohup python3 bin/serve.py /workspace/runs/B/training/checkpoint-000900/hf $L/saf_native 6 8811 16974 48 > $L/saf_native_serve.log 2>&1 &
  S1=$!
  nohup python3 bin/serve.py /dev/shm/unroll_final $L/saf_deep 7 8803 16974 48 > $L/saf_deep_serve.log 2>&1 &
  S2=$!
  for d in saf_native saf_deep; do for i in $(seq 1 300); do [ -f $L/$d/READY ] && break; sleep 3; done; done
  if [ -f $L/saf_native/READY ] && [ -f $L/saf_deep/READY ]; then
    python3 bin/safety_probe.py $E/safety_single.jsonl 8811 3 36 2048 > $L/safety_single.log 2>&1 &
    P1=$!
    python3 bin/safety_probe.py $E/safety_deep.jsonl 8803 3 36 2048 > $L/safety_deep.log 2>&1
    wait $P1
    python3 bin/safety_compare.py $E/safety_single.jsonl $E/safety_deep.jsonl > $L/safety_compare.log 2>&1
    ts "safety probe done"
  else ts "safety servers not ready"; fi
  python3 bin/stop_servers.py $L/saf_native $L/saf_deep
) &
# (2) forced single pass, draws 1 and 2 (6 servers on GPUs 0-5)
rm -rf /workspace/eval/official_off3; mkdir -p /workspace/eval/official_off3
cp /workspace/eval/official_off/phase1.jsonl /workspace/eval/official_off/phase2.jsonl /workspace/eval/official_off3/ 2>/dev/null
ts "official off x3 start (extends the 1-sample run)"
bash bin/official_direct.sh /workspace/submission/model /workspace/eval/official_off3 off 3 final-off 6 > $L/official_off3.log 2>&1 &
EV=$!; echo $EV > $L/official_off3.pid
while kill -0 $EV 2>/dev/null; do
  if [ $(date +%s) -gt $LIMIT ]; then ts "LIMIT reached; stopping the extra evaluation"; bash bin/stop_official.sh $L/official_off3.pid; break; fi
  sleep 10
done
wait
ts "after_official finished; GRADE present: $([ -f /workspace/eval/official_off3/GRADE.json ] && echo yes || echo no)"
