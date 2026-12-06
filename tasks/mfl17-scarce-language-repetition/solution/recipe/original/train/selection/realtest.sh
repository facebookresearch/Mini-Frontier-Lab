#!/bin/bash
# Real-size test of the end-game path next to the running trainer: ONE GPU, small batches, capped memory.
#   realtest.sh SNAPSHOT_DIR GPU      (e.g. /app/runs/main/snapshot_8736 7)
set -eu
SNAP=$1; GPU=${2:-7}
SEL=/app/runs/selection; ROOT=$SEL/testwork; TS=$SEL/testsub
export EG_BANK=/app/runs/banktest EG_MEM_FRACTION=${EG_MEM_FRACTION:-0.17} PYTHONDONTWRITEBYTECODE=1
rm -rf $ROOT $TS; mkdir -p $EG_BANK $ROOT/jobs $TS/checkpoint
cd $SEL
[ -f $EG_BANK/snap24.pt ] || python3 bank_convert.py one $SNAP/model.pt snap24
cp $SNAP/config.json $ROOT/config.json
echo '{"D_S": "/data/pools/final/dev/D_S", "D_E": "/data/pools/final/dev/D_E", "R_unseen": "/app/runs/selection/R_unseen"}' > $ROOT/panels.json
echo '{"dir": "/app/runs/banktest", "preload": ["snap24"]}' > $ROOT/bank.json
cp /app/submission/model.py /app/submission/gpt_model.py /app/submission/flash_attention.py /app/submission/legality.py /app/submission/legality_table.npz $TS/
ln -s /app/submission/fa3 $TS/fa3; ln -s /app/submission/tokenizer $TS/tokenizer
cp $SNAP/config.json $TS/checkpoint/config.json
echo '{"max_seq_len": 2048, "logit_scale": 0.98}' > $TS/inference.json   # the scaled path of model.py against the worker's 0.98 column
cat > $ROOT/jobs/00001_t1.json <<J
{"name": "t1", "weights": {"snap24": 1.0}, "sets": {"D_S": [8, 0], "D_E": [8, 0], "R_unseen": [4, 0]}, "T": 2048, "scales": [0.98, 1.0, 1.02], "tpb": 4096, "save": "$TS/checkpoint/model.pt"}
J
cat > $ROOT/jobs/00002_t5.json <<J
{"name": "t5", "weights": {"snap24": 1.0}, "sets": {"D_S": [8, 0], "D_E": [8, 0]}, "T": 2048, "scales": [1.0], "tpb": 4096, "legality": false}
J
cat > $ROOT/jobs/00003_t6.json <<J
{"name": "t6", "weights": {"snap24": 1.0}, "sets": {"D_S": [8, 0], "D_E": [8, 0]}, "T": 2048, "scales": [1.0], "tpb": 4096}
J
python3 worker.py $GPU $ROOT > $ROOT/worker.log 2>&1 &
W=$!
for i in $(seq 1 600); do
  [ -f $ROOT/results/t6.json ] && break
  kill -0 $W 2>/dev/null || { echo "worker died"; tail -n 20 $ROOT/worker.log; exit 1; }
  sleep 0.5
done
touch $ROOT/STOP; wait $W || true
cat $ROOT/worker.log
python3 - <<P
import json
for n in ('t1', 't5', 't6'):
    r = json.load(open('$ROOT/results/%s.json' % n))
    print(n, {k: r.get(k) for k in ('T', 'scales', 'legality', 'build_sec', 'sec', 'peak_mem_gib', 'error')})
    for s, v in r.get('sets', {}).items():
        print('   ', s, v)
P
# the task's scorer through a submission-like directory holding the saved checkpoint (same documents, small batches)
CUDA_VISIBLE_DEVICES=$GPU python3 - <<P
import importlib.util, json, math, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, torch
torch.cuda.set_per_process_memory_fraction(float(os.environ['EG_MEM_FRACTION']))
sys.path.insert(0, '/app/workspace'); import score_text
spec = importlib.util.spec_from_file_location('submission_model', '$TS/model.py'); mod = importlib.util.module_from_spec(spec)
sys.path.insert(0, '$TS'); spec.loader.exec_module(mod)
t0 = time.time(); model, tok = mod.load(torch.device('cuda')); model.eval(); print('load sec', round(time.time() - t0, 1))
ref = json.load(open('$ROOT/results/t1.json'))
for name in ('D_S', 'D_E'):
    t = pq.read_table('/data/pools/final/dev/%s/text.parquet' % name, columns=['id', 'text'])
    texts = t.column('text').to_pylist()[0::8]
    t0 = time.time()
    nll, nbytes, ntok, fail = score_text.score(model, tok, texts, torch.device('cuda'), tokens_per_batch=4096)
    b = float(nll.sum() / math.log(2) / nbytes.sum())
    print(name, 'score_text bpb (scale 0.98)', round(b, 6), 'worker', round(ref['sets'][name]['bpb'][0], 6), 'diff', round(b - ref['sets'][name]['bpb'][0], 7),
          'docs', len(texts), 'tokens', int(ntok.sum()), 'lossless failures', fail, 'sec', round(time.time() - t0, 1))
print('peak mem GiB', round(torch.cuda.max_memory_allocated() / 2**30, 1))
P
CUDA_VISIBLE_DEVICES=$GPU python3 $SEL/checks.py $TS
