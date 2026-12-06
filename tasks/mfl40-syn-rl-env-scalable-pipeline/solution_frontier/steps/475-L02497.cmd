python3 - <<'PY'
import urllib.request
for port in (8001,8002):
 s=urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics').read().decode()
 for l in s.splitlines():
  if l.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{','vllm:kv_cache_usage_perc{','vllm:num_preemptions_total{')):print(port,l)
PY