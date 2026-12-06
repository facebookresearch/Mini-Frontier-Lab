curl -s http://127.0.0.1:8001/metrics | rg '^vllm:(num_requests_running|num_requests_waiting\{|kv_cache_usage_perc)' | head -8; ls -U /app/output/tasks | wc -l; ls -U /tmp/lab/legacy_parents | wc -l; ls -U /tmp/lab/near | wc -l; python3 - <<'PY'
from sample import *
from collections import Counter
s=stats();print(Counter(b for r in s.values() for k,b in r));print([(n,v) for (n,h),v in s.items() if any(b=='F' for k,b in v)][:19])
PY