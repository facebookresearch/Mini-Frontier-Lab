cd /tmp/lab && python3 - <<'PY'
import urllib.request as u
for port in [8001,8002]:
 s=u.urlopen(f'http://127.0.0.1:{port}/metrics').read().decode().splitlines()
 print(port,[v.split('}')[-1] for v in s if v.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{','vllm:generation_tokens_total{','vllm:kv_cache_usage_perc{'))][:15])
PY
cat /tmp/lab/logs/repair | tail -3; rg 'Avg generation throughput' /var/log/rsi/vllm_qwen_8001.log | tail -2 | cut -c1-220; ls /tmp/lab/adm | wc -l; tail -2 /tmp/lab/logs/manual; cat /tmp/lab/logs/interauth | tail -2; date -u