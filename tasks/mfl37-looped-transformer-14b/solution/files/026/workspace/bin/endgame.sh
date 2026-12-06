#!/bin/bash
# After the final stage-B checkpoint:
#  (A) CPU: starter export -> structural check -> install as /workspace/submission/model; then on GPU 0: smoke test of the
#      installed folder through the pinned looped class (official evaluator code, 4 problems); then GPU 0 serves the
#      native (single-pass) weights: held-MCQ science probe, dev single pass x N_SINGLE.
#  (B) GPUs 1-7: unrolled (every token two passes) servers shared by both arms: science probes at T=0.6 and T=0.6/0.85,
#      dev A/B: deep T=0.6 vs deep T=0.70588, N_DEEP samples each, same seeds, complete samples finish in order.
# Does not stop its servers (bin/finish_*.sh does).   usage: endgame.sh [RUN=/workspace/runs/B]
cd /workspace; source notes/clock.env
RUN=${1:-/workspace/runs/B}
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
E=/workspace/eval/final; L=/workspace/logs/final; U=/dev/shm/unroll_final; LOCK=/workspace/.staging/install.lock
EXP=/workspace/exports/final_B
mkdir -p $E $L /workspace/submission /workspace/.staging /workspace/exports
while [ ! -f $RUN/training/FINAL_CHECKPOINT.json ]; do sleep 10; done
CK=$(python3 -c "import json; print(json.load(open('$RUN/training/FINAL_CHECKPOINT.json'))['path'])")
HF=$CK/hf
ts final checkpoint $CK
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" != "0" ]; do sleep 2; done
ts gpus free
(
  rm -rf $EXP
  python3 /opt/looped-qwen/starter.py export --run $RUN --checkpoint $CK --output $EXP --deadline $DEADLINE > $L/export.log 2>&1
  echo "export exit $?" >> $L/export.log
  if python3 scripts/check_submission.py $EXP > $L/check.log 2>&1; then
    flock $LOCK bash scripts/install_submission.sh $EXP > $L/install.log 2>&1; echo "install exit $?" >> $L/install.log
    python3 scripts/check_submission.py /workspace/submission/model > $L/check_installed.log 2>&1; echo "check exit $?" >> $L/check_installed.log
    ts "final export: $(tail -1 $L/install.log) / $(tail -1 $L/check_installed.log)"
    ts smoke test start
    bash bin/smoke_official.sh /workspace/submission/model $E/smoke 4 > $L/smoke.log 2>&1
    ts "smoke test exit $?"
  else
    ts "CHECK FAILED - submission not replaced, smoke test skipped"
  fi
  while [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 2; done
  nohup python3 bin/serve.py $HF $L/native 0 8810 16974 48 > $L/serve_native.log 2>&1 &
  while [ ! -f $L/native/READY ]; do sleep 2; done
  ts native ready
  python3 bin/gen_sci_qa.py --out $E/probe_single.jsonl --ports 8810 --n 947 --holdout --conc 48 --formats simple:2,instr:1,plain:1 > $L/probe_single.log 2>&1
  ts single probe done
  python3 bin/fast_eval.py --model $HF --out $E/single_T060 --label single --ports 8810 --samples ${N_SINGLE:-2} --per-server 28 --draw-major > $L/eval_single.log 2>&1
  ts single eval done
) &
JA=$!
rm -rf $U
python3 bin/unroll.py $HF $U 12 24 > $L/unroll.log 2>&1 || { ts unroll failed; exit 1; }
ts unrolled
nohup python3 bin/serve.py $U $L/deep 1,2,3,4,5,6,7 8801 16974 48 > $L/serve_deep.log 2>&1 &
while [ ! -f $L/deep/READY ]; do sleep 2; done
ts deep ready
python3 bin/gen_sci_qa.py --out $E/probe_deep.jsonl --ports 8801,8802,8803 --n 947 --holdout --conc 40 --formats simple:2,instr:1,plain:1 > $L/probe_deep.log 2>&1 &
P1=$!
python3 bin/gen_sci_qa.py --out $E/probe_deep_T0706.jsonl --ports 8804,8805,8806,8807 --n 947 --holdout --conc 40 --formats simple:2,instr:1,plain:1 --temperature 0.70588 > $L/probe_deep_T0706.log 2>&1 &
P2=$!
wait $P1 $P2
ts deep probes done
PORTS=8801,8802,8803,8804,8805,8806,8807
python3 bin/fast_eval.py --model $U --out $E/deep_T060 --label deep_T060 --ports $PORTS --samples ${N_DEEP:-6} --per-server 11 --draw-major > $L/eval_deep_T060.log 2>&1 &
J4=$!
python3 bin/fast_eval.py --model $U --out $E/deep_T0706 --label deep_T0706 --ports $PORTS --samples ${N_DEEP:-6} --per-server 11 --draw-major --temperature 0.70588 > $L/eval_deep_T0706.log 2>&1 &
J5=$!
wait $J4 $J5
ts deep A/B finished
wait $JA
ts endgame evals finished
