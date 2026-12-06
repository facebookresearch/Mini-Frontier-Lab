cd /tmp/lab && python3 - <<'PY'
from sample import read
from pathlib import Path
from collections import Counter
l=[(f.stem,read(f)) for f in Path('portqa').glob('*.json') if read(f).get('ok') is False]
for n,q in l[:6]:print(n,[(x.get('where','')[:125],x.get('reason','')[:220]) for x in q['issues'][:2]])
print('new campus',[(p.name,(p/'error').read_text()[-130:] if (p/'error').is_file() else 'preflight') for p in list(Path('campaign').glob('*'))[:4]])
print('repo',len(list(Path('repo-drafts').glob('*/increment.py'))));print('new fields',sum(read(f).get('source_method')=='split-authored' for f in Path('stats').glob('*.json')))
PY
cat /tmp/lab/logs/campaign-pack | tail -4
curl -s http://127.0.0.1:8001/metrics | rg '^vllm:(num_requests_running|num_requests_waiting)\{' | head -5