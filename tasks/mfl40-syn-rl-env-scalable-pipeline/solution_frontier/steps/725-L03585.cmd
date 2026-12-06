curl -s http://127.0.0.1:8002/metrics | rg '^vllm:(num_requests_running|num_requests_waiting)\{' ; curl -s http://127.0.0.1:8001/metrics | rg '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)\{' | tail -6; python3 - <<'PY'
from pack import R
from sample import read
from collections import Counter
z=Counter();e=[]
for f in (R/'sql-batches').glob('*/*/*.json'):
 j=read(f)
 for r in j['rows']:
  z[(j['origin'].split('-')[0],r['status'])]+=1
  if r['status'] not in ('pass','limit'):e.append((j['task'],j['origin'],r))
print(z);print(e[:2])
PY