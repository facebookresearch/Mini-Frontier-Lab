cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
from collections import Counter
print('compiled',len(list(Path('sqlvm').glob('*/report.sql'))))
print('incoming',Counter(read(q).get('fam') for q in Path('work').glob('*.info')).most_common(15))
for z in ['campaign-auth','campaign-pack','release-review2','audit3','near2','learner-triage','manual-codefix','repo-author','sqlvm','coverage2']:
 print(z,(Path('logs')/z).read_text()[-145:])
PY
curl -s http://127.0.0.1:8002/metrics | rg '^vllm:(num_requests_running|num_requests_waiting)\{' | head -3
ps -eo pid,cmd | rg '/tmp/lab|python3 -u (manual|split)' | awk 'length($0)<110' | head -15