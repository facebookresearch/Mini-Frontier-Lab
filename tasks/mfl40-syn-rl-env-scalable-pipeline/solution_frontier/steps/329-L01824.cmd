cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
from collections import Counter
import os
print('additional', len(list(Path('additional').glob('*/additional.py'))),'archive',len(list(Path('archive').glob('*/archive.native'))))
for fn in ['draft','extra']:
 pass
print('total top',Counter(s.get('fam') for f in Path('stats').glob('*.json') for s in [read(f)]))
for txt in ['https://','\n']:
 pass
print('wip gaps',sum(1 for f in Path('legacy_write').glob('*/program.py')),sum(1 for f in Path('legacy_write').glob('*/cases.py')),len(list(Path('legacy_parents').iterdir())))
print('new case errors',len(list(Path('additional').glob('*/error-*'))))
print(Path('work/legacy-tape-meter-reducer-portable.info').exists())
PY
curl -s http://127.0.0.1:8002/metrics | rg '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)' | head -12
curl -s http://127.0.0.1:8001/metrics | rg '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)' | head -12