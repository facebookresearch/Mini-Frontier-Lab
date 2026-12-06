#!/bin/bash
# Epoch-1 pause: science QA + self QA from the epoch-1 single pass (7 GPUs), held-MCQ probes (single; deep on GPU 7).
cd /workspace
CKD=/workspace/runs/A/training/checkpoint-000113
CK=$CKD/hf
P=/workspace/logs/pause1; S=/workspace/gen/stageB; U=/dev/shm/unroll_e1
mkdir -p $P $S
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
gpu_busy() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l; }
ts waiting for checkpoint
while [ ! -f $CKD/CHECKPOINT.json ]; do sleep 3; done
ts checkpoint present
while [ "$(gpu_busy)" != "0" ]; do sleep 2; done
ts gpus free
nohup python3 bin/serve.py $CK $P/native 0,1,2,3,4,5,6 8700 5200 304 > $P/serve_native.log 2>&1 &
(
  rm -rf $U
  python3 bin/unroll.py $CK $U 12 24 > $P/unroll.log 2>&1 || { echo unroll failed; exit 1; }
  ts unrolled
  nohup python3 bin/serve.py $U $P/deep 7 8710 5200 144 > $P/serve_deep.log 2>&1 &
  while [ ! -f $P/deep/READY ]; do sleep 2; done
  ts deep server ready
  python3 bin/gen_sci_qa.py --out $S/probe_e1_deep.jsonl --ports 8710 --n 947 --holdout --conc 128 --formats simple:2,instr:1,plain:1 > $P/probe_deep.log 2>&1
  ts deep probe done
  touch $P/DEEP_DONE
) > $P/deep_side.log 2>&1 &
while [ ! -f $P/native/READY ]; do sleep 2; done
ts native servers ready
nohup python3 bin/gen_sci_qa.py --out $S/sci_raw.jsonl --ports 8700,8701,8702,8703 --n 20000 --time-limit ${SCI_SECONDS:-300} > $P/sci.log 2>&1 &
SCI=$!
nohup python3 bin/selfgen_ports.py $S/self 8704,8705,8706 24000 4500 0 0 > $P/self.log 2>&1 &
SELF=$!
python3 bin/gen_sci_qa.py --out $S/probe_e1_single.jsonl --ports 8704,8705,8706 --n 947 --holdout --conc 32 --formats simple:2,instr:1,plain:1 > $P/probe_single.log 2>&1
ts single probe done
wait $SCI; ts sci done
wait $SELF; ts self done
python3 bin/build_sci_rows.py $S/sci_raw.jsonl $S/sci_rows.jsonl > $P/build_sci.log 2>&1
ts rows built
for i in $(seq 45); do [ -f $P/DEEP_DONE ] && break; sleep 2; done
python3 bin/stop_servers.py $P/native $P/deep
ts servers stopped
touch $P/PAUSE_DONE
