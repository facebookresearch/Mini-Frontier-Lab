#!/usr/bin/env bash
# usage: acc.sh 'dev json' N G [skip] [traffic]  -> tok/s, TPOT and mean acceptance length for N concurrent prompts x G tokens
echo "$1" > /tmp/dsv41_dev.json; sleep 2
get() { curl -s localhost:8000/metrics | grep -E "^vllm:spec_decode_num_(accepted_tokens|drafts|draft_tokens)_total" | awk '{s[$1]+=$2} END {for (k in s) print k, s[k]}' | sort; }
m0=$(get)
r=$(python3 /app/work/bench/probe_real.py -n $2 -g $3 --skip ${4:-0} --traffic ${5:-/app/traffic/reasoning.jsonl.gz})
m1=$(get)
python3 - "$m0" "$m1" "$r" "$1" <<'PY'
import sys, json
def parse(s):
    d = {}
    for l in s.strip().splitlines():
        k, v = l.split(); d[k.split("{")[0]] = d.get(k.split("{")[0], 0) + float(v)
    return d
a, b = parse(sys.argv[1]), parse(sys.argv[2]); r = json.loads(sys.argv[3])
acc = b["vllm:spec_decode_num_accepted_tokens_total"] - a["vllm:spec_decode_num_accepted_tokens_total"]
dr = b["vllm:spec_decode_num_drafts_total"] - a["vllm:spec_decode_num_drafts_total"]
dt = b.get("vllm:spec_decode_num_draft_tokens_total", 0) - a.get("vllm:spec_decode_num_draft_tokens_total", 0)
print(f"{sys.argv[4]:40s} tok/s={r['tok_s']:8.1f} tpot50={r['tpot_p50_ms']:6.2f}ms mean_accept_len={1 + acc / max(1, dr):.3f} draft_tok/step={dt/max(1,dr):.2f}")
PY
