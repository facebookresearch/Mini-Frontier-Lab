#!/bin/bash
# Pause after stage A (epoch 1): the epoch-1 checkpoint (single pass) writes rehearsal rows; an unrolled copy is probed.
cd /workspace
CK=${1:-/workspace/runs/A/training/checkpoint-000113/hf}
P=/workspace/logs/pause1; S=/workspace/gen/stageB; U=/dev/shm/unroll_e1
mkdir -p $P $S /workspace/eval
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
ts start
nohup python3 bin/serve.py $CK $P/native 0,1,2,3,4,5 8700 5200 272 > $P/serve_native.log 2>&1 &
(
  rm -rf $U
  python3 bin/unroll.py $CK $U 12 24 > $P/unroll.log 2>&1 || { echo unroll failed; exit 1; }
  ts unrolled
  nohup python3 bin/serve.py $U $P/deep 6,7 8710 20608 128 > $P/serve_deep.log 2>&1 &
  while [ ! -f $P/deep/READY ]; do sleep 2; done
  ts deep servers ready
  python3 bin/gen_sci_qa.py --out $S/probe_e1_deep.jsonl --ports 8710,8711 --n 947 --holdout --conc 128 --formats simple:2,instr:1,plain:1 > $P/probe_deep.log 2>&1
  ts deep probe done
  python3 bin/fast_eval.py --model $U --out /workspace/eval/e1_deep_probe --label e1_deep --ports 8710,8711 --samples 1 --per-server 48 --limit ${DEV_LIMIT:-80} > $P/dev_probe.log 2>&1
  ts dev probe done
  touch $P/DEEP_DONE
) > $P/deep_side.log 2>&1 &
while [ ! -f $P/native/READY ]; do sleep 2; done
ts native servers ready
nohup python3 bin/gen_sci_qa.py --out $S/sci_raw.jsonl --ports 8700,8701,8702 --n ${SCI_N:-14000} > $P/sci.log 2>&1 &
SCI=$!
nohup python3 bin/selfgen_ports.py $S/self 8703,8704,8705 24000 4500 3000 200 > $P/self.log 2>&1 &
SELF=$!
python3 bin/gen_sci_qa.py --out $S/probe_e1_single.jsonl --ports 8703,8704,8705 --n 947 --holdout --conc 32 --formats simple:2,instr:1,plain:1 > $P/probe_single.log 2>&1
ts single probe done
wait $SCI; ts sci done
wait $SELF; ts self done
python3 bin/stop_servers.py $P/native
python3 bin/build_sci_rows.py $S/sci_raw.jsonl $S/sci_rows.jsonl > $P/build_sci.log 2>&1
ts rows built
touch $P/NATIVE_DONE
