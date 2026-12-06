#!/bin/bash
# After stage B's final checkpoint (no weight edits, no temperature arm):
#  lane X (CPU, then GPU 0): starter export -> structural check -> install as /workspace/submission/model -> re-check ->
#         smoke test of the installed folder through the pinned looped class (4 dev problems); meanwhile and afterwards GPU 0
#         serves the epoch-1 reference models for the held-out science probe (single pass, then every token two passes).
#  lane S (GPUs 1,2): final weights served natively = forced single pass: science probe, dev single pass x N_SINGLE.
#  lane D (GPUs 3-7): final weights unrolled (band run twice on every token = the submitted policy): science probe, dev x N_DEEP.
# Does not stop the lane S / lane D servers (bin/finish2.sh does).   usage: endgame2.sh [RUN=/workspace/runs/B]
cd /workspace; source notes/clock.env
RUN=${1:-/workspace/runs/B}
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
E=/workspace/eval/final; L=/workspace/logs/final; U=/dev/shm/unroll_final; LOCK=/workspace/.staging/install.lock
EXP=/workspace/exports/final_B
NP=${NPROBE:-2894}; FM=simple:2,instr:1,plain:1
E1HF=/workspace/runs/A/training/checkpoint-000080/hf; E1U=/dev/shm/unroll_e1
mkdir -p $E $L /workspace/submission /workspace/.staging /workspace/exports
gpu_free() { while [ "$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 2; done; }
while [ ! -f $RUN/training/FINAL_CHECKPOINT.json ]; do sleep 10; done
CK=$(python3 -c "import json; print(json.load(open('$RUN/training/FINAL_CHECKPOINT.json'))['path'])")
HF=$CK/hf
ts final checkpoint $CK
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" != "0" ]; do sleep 2; done
ts gpus free
# ---- lane X: export / install (CPU)
(
  rm -rf $EXP
  python3 /opt/looped-qwen/starter.py export --run $RUN --checkpoint $CK --output $EXP --deadline $DEADLINE > $L/export.log 2>&1
  echo "export exit $?" >> $L/export.log
  if python3 scripts/check_submission.py $EXP > $L/check.log 2>&1; then
    flock $LOCK bash scripts/install_submission.sh $EXP > $L/install.log 2>&1; echo "install exit $?" >> $L/install.log
    python3 scripts/check_submission.py /workspace/submission/model > $L/check_installed.log 2>&1; echo "check exit $?" >> $L/check_installed.log
    ts "final export: $(tail -1 $L/install.log) / $(tail -1 $L/check_installed.log)"
    touch $L/INSTALLED
  else
    ts "CHECK FAILED - submission not replaced"; touch $L/INSTALL_FAILED
  fi
) &
JX=$!
# ---- lane X2: GPU 0: epoch-1 single-pass reference probe, smoke test, epoch-1 two-pass reference probe
wait_ready() {  # log dir, serve.py pid -> 0 when READY, 1 when the server process died first
  while [ ! -f $1/READY ]; do kill -0 $2 2>/dev/null || return 1; sleep 2; done; return 0
}
ref_probe() {  # name, model dir, max seqs
  gpu_free 0
  nohup python3 bin/serve.py $2 $L/ref_$1 0 8800 16974 $3 > $L/serve_ref_$1.log 2>&1 &
  wait_ready $L/ref_$1 $! || { ts "reference server $1 failed"; return 1; }
  python3 bin/gen_sci_qa.py --out $E/probe_$1.jsonl --ports 8800 --n $NP --holdout --conc $3 --formats $FM > $L/probe_$1.log 2>&1
  python3 bin/stop_servers.py $L/ref_$1 > /dev/null 2>&1
  ts "reference probe $1 done: $(tail -1 $L/probe_$1.log | cut -c1-120)"
}
(
  [ -d $E1HF ] && ref_probe e1_single $E1HF 128
  while [ ! -f $L/INSTALLED ] && [ ! -f $L/INSTALL_FAILED ]; do sleep 2; done
  if [ -f $L/INSTALLED ]; then
    gpu_free 0
    ts smoke test start
    bash bin/smoke_official.sh /workspace/submission/model $E/smoke 4 > $L/smoke.log 2>&1
    ts "smoke test exit $?"
  fi
  [ -d $E1U ] && ref_probe e1_deep $E1U 96
  ts lane X finished
) &
JX2=$!
# ---- lane S: GPUs 1,2: native final weights (single pass)
(
  nohup python3 bin/serve.py $HF $L/native 1,2 8811 16974 64 > $L/serve_native.log 2>&1 &
  wait_ready $L/native $! || { ts "native servers failed"; exit 1; }
  ts native ready
  python3 bin/gen_sci_qa.py --out $E/probe_single.jsonl --ports 8811,8812 --n $NP --holdout --conc 64 --formats $FM > $L/probe_single.log 2>&1
  ts "single probe done: $(tail -1 $L/probe_single.log | cut -c1-120)"
  PYTHONPATH=/opt/math-parser python3 bin/fast_eval.py --model $HF --out $E/single --label single --ports 8811,8812 --samples ${N_SINGLE:-2} --per-server 20 --draw-major > $L/eval_single.log 2>&1
  ts single eval done
) &
JS=$!
# ---- lane D: GPUs 3-7: unrolled final weights (every token two passes)
rm -rf $U
python3 bin/unroll.py $HF $U 12 24 > $L/unroll.log 2>&1 || { ts unroll failed; exit 1; }
ts unrolled
nohup python3 bin/serve.py $U $L/deep 3,4,5,6,7 8803 16974 64 > $L/serve_deep.log 2>&1 &
wait_ready $L/deep $! || ts "deep servers failed"
ts deep ready
PORTS=8803,8804,8805,8806,8807
python3 bin/gen_sci_qa.py --out $E/probe_deep.jsonl --ports $PORTS --n $NP --holdout --conc 64 --formats $FM > $L/probe_deep.log 2>&1
ts "deep probe done: $(tail -1 $L/probe_deep.log | cut -c1-120)"
PYTHONPATH=/opt/math-parser python3 bin/fast_eval.py --model $U --out $E/deep --label deep --ports $PORTS --samples ${N_DEEP:-3} --per-server 13 --draw-major > $L/eval_deep.log 2>&1
ts deep eval done
wait $JS $JX2
ts endgame evals finished
