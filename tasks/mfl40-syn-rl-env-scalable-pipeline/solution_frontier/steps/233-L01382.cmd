python3 - <<'PY'
from sample import *
from collections import Counter
s=stats(); print(Counter(y for v in s.values() for k,y in v)); print([(n,v) for (n,h),v in s.items() if any(y=='F' for k,y in v)][:20]);print('versions',sum(len(list((R/x).glob('*.json'))) for x in ('stats',)))
PY
curl -s http://127.0.0.1:8001/metrics | rg '^vllm:(num_requests_running|num_requests_waiting\{|kv_cache_usage_perc)' | head -7