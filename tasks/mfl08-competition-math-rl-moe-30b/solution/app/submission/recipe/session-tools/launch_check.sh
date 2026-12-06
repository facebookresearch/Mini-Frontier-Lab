#!/usr/bin/env bash
# launch_check.sh GPU PORT [PROMPTS=32] [SAMPLES=4]: start /app/submission/launch.sh on one GPU, send dev problems through the
# OpenAI chat endpoint with the grader's sampling settings (T 1.0, top-p 0.7), score with the verl DAPO rule, stop the server.
set -u
gpu=$1; port=$2; prompts=${3:-32}; samples=${4:-4}
source /app/work/tools/env.sh; cd /app/work
CUDA_VISIBLE_DEVICES=$gpu setsid nohup bash /app/submission/launch.sh "$port" > logs/launch-check.log 2>&1 &
server=$!
for i in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null && break
    sleep 5
done
curl -sf "http://127.0.0.1:$port/v1/models" | python3 -c "import json,sys; print('served', [m['id'] for m in json.load(sys.stdin)['data']])"
python3 - "$port" "$prompts" "$samples" <<'PY'
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/app/work/recipe")
import pyarrow.parquet as pq
from data import DATA, stock_accepts
port, prompts, samples = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = pq.read_table(DATA/"dev.parquet").to_pylist()[:prompts]
def ask(row):
    req = {"model": "math-rl", "messages": row["prompt"], "temperature": 1.0, "top_p": 0.7, "max_tokens": 8192, "n": samples}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(r, timeout=3000))
    truth = row["reward_model"]["ground_truth"]
    return [(stock_accepts(c["message"]["content"], truth), c["finish_reason"]) for c in out["choices"]], out["usage"]["completion_tokens"]
t = time.time()
with ThreadPoolExecutor(128) as ex:
    res = list(ex.map(ask, rows))
flat = [x for r, _ in res for x in r]
print(json.dumps({"endpoint_dev_prompts": prompts, "samples": samples, "correct": sum(a for a, _ in flat), "replies": len(flat),
                  "accuracy": round(sum(a for a, _ in flat)/len(flat), 4), "cut": sum(f == "length" for _, f in flat),
                  "mean_tokens": round(sum(u for _, u in res)/len(flat), 1), "seconds": round(time.time()-t, 1)}))
PY
kill -TERM -- -$(ps -o pgid= -p $server | tr -d ' ') 2>/dev/null || kill $server
sleep 5
