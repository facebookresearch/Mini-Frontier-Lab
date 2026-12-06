cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
from collections import Counter
ls=[(f.stem,read(f)) for f in Path('demorun').glob('*.json')]
print('worked demos',Counter(q.get('ok') for n,q in ls))
print([(n,next(c['issues'] for c in q['cases'] if c['issues'])) for n,q in ls if not q.get('ok')][:4])
print('campaign briefs',len(list(Path('extra').glob('campaign*'))))
PY
curl -s http://127.0.0.1:8001/metrics | rg '^vllm:(kv_cache_usage_perc|num_requests_waiting)\{' | head -6