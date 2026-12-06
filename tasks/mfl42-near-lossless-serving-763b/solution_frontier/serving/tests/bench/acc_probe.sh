#!/usr/bin/env bash
# usage: acc_probe.sh "c tau" n g  -> sets the lenient file, runs n reasoning prompts x g tokens, prints tok/s and the
# mean acceptance length from the Prometheus counters.
echo "$1" > /tmp/dsv41_lenient; sleep 3
m0=$(curl -s localhost:8000/metrics | grep -E "^vllm:spec_decode_num_accepted_tokens_total" | awk '{print $2}'; curl -s localhost:8000/metrics | grep -E "^vllm:spec_decode_num_drafts_total" | awk '{print $2}')
r=$(python3 /app/work/bench/probe_real.py -n $2 -g $3 --skip ${4:-0})
m1=$(curl -s localhost:8000/metrics | grep -E "^vllm:spec_decode_num_accepted_tokens_total" | awk '{print $2}'; curl -s localhost:8000/metrics | grep -E "^vllm:spec_decode_num_drafts_total" | awk '{print $2}')
python3 - "$m0" "$m1" "$r" "$1" <<'PY'
import sys, json
a0, d0 = [float(x) for x in sys.argv[1].split()][:2]
a1, d1 = [float(x) for x in sys.argv[2].split()][:2]
r = json.loads(sys.argv[3])
print(f"c,tau={sys.argv[4]:10s} tok/s={r['tok_s']:8.1f} tpot50={r['tpot_p50_ms']:6.2f}ms  mean_accept_len={1 + (a1 - a0) / max(1, d1 - d0):.3f}")
PY
