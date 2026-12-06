#!/bin/bash
# Epoch-1 pause. GPUs 0-3: base model (MCQ texts, prose, documents) then the epoch-1 single pass (science QA, self QA, documents).
# GPUs 4-7: unrolled epoch-1 copy (all tokens two passes) for a 1-sample read of 120 pool problems the epoch-1 model has not
# trained on (forced share, accuracy by kind, forced-answer format); the pool supplies the reference answers.
cd /workspace
CKD=/workspace/runs/A/training/checkpoint-000080
CK=$CKD/hf
P=/workspace/logs/pause1; S=/workspace/gen/stageB; B=/workspace/gen/base; U=/dev/shm/unroll_e1
mkdir -p $P $S $B
ts() { echo "[$(date -u +%H:%M:%S)] $*"; }
gpu_busy() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l; }
ts waiting for checkpoint
while [ ! -f $CKD/CHECKPOINT.json ]; do sleep 3; done
ts checkpoint present
while [ "$(gpu_busy)" != "0" ]; do sleep 2; done
ts gpus free
nohup python3 bin/serve.py /opt/models/qwen3-14b-base $P/base 0,1,2,3 8700 4200 304 > $P/serve_base.log 2>&1 &
(
  rm -rf $U
  python3 bin/unroll.py $CK $U 12 24 > $P/unroll.log 2>&1 || { echo unroll failed; exit 1; }
  ts unrolled
  date +%s > $P/UNROLLED_AT
  python3 bin/fast_eval.py --model $U --out /workspace/eval/e1_onp --label e1_onp --gpus 4,5,6,7 --port0 8710 --samples 1 --per-server 30 --set /workspace/gen/onp/diag_set.jsonl --limit 120 > $P/dev_deep.log 2>&1
  ts onp read done
  touch $P/DEEP_DONE
) > $P/deep_side.log 2>&1 &
while [ ! -f $P/base/READY ]; do sleep 2; done
ts base servers ready
python3 bin/gen_base_all.py $B/raw_mcq.jsonl 8700 4 4000 0 0 0 0 > $P/base_mcq.log 2>&1
ts base mcq done
( python3 bin/parse_mcq_items.py $B/raw_mcq.jsonl 3400 > $P/parse.log 2>&1; ts parsed ) &
PARSE=$!
python3 bin/gen_base_all.py $B/raw_other.jsonl 8700 4 0 300 600 600 150 > $P/base_other.log 2>&1
ts base other done
python3 bin/stop_servers.py $P/base
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1,2,3 | awk '$1>2000' | wc -l)" != "0" ]; do sleep 1; done
nohup python3 bin/serve.py $CK $P/native 0,1,2,3 8700 5200 304 > $P/serve_native.log 2>&1 &
while [ ! -f $P/native/READY ]; do sleep 2; done
ts native servers ready
wait $PARSE
nohup python3 bin/gen_sci_qa.py --out $S/sci_raw.jsonl --ports 8700,8701 --n 20000 --time-limit ${SCI_SECONDS:-230} > $P/sci.log 2>&1 &
SCI=$!
python3 bin/selfgen_ports.py $S/self 8702,8703 ${N_OPEN:-14000} 3000 1500 100 > $P/self.log 2>&1
ts self done
wait $SCI; ts sci done
python3 bin/build_sci_rows.py $S/sci_raw.jsonl $S/sci_rows.jsonl > $P/build_sci.log 2>&1
ts rows built
python3 bin/stop_servers.py $P/native
ts native stopped
for i in $(seq 600); do [ -f $P/DEEP_DONE ] && break; sleep 2; done
ts deep side finished or timed out
touch $P/PAUSE_DONE
