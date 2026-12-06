rg -n 'client =|Limits\(' /app/harness/harness_ext/stream_relay.py; rg -o 'upstream [^:]{0,20}: [^ ]+' /var/log/rsi/relay.log | sort | uniq -c | tail -5; python3 - <<'PY'
from pathlib import Path as P
import urllib.request
m=urllib.request.urlopen('http://127.0.0.1:8001/metrics').read().decode()
for l in m.splitlines():
 if l.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{','vllm:kv_cache_usage_perc{')):print(l)
PY