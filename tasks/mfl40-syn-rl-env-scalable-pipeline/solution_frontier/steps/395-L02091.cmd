cd /tmp/lab && python3 - <<'PY'
from sample import read,stats
from pathlib import Path
from collections import Counter
r=stats();print(Counter(v for l in r.values() for k,v in l),'dups',sum(len(v)-len(set(k for k,s in v)) for v in r.values()))
print('real failures', [(n,rr) for (n,h),rr in r.items() if any(b=='F' for k,b in rr)])
print('DSC',len(list(Path('extra').glob('campaign*'))),'raw',len(list(Path('campaign').glob('*'))))
print('rank0',Counter(g.get('fam') for g in read(Path('panel.json')).values()))
print('admissions stress',[(f.stem,read(f)['ok']) for f in Path('adm').glob('*at-scale*.json')])
print('raft replay',Path('logs/raft-replay').read_text()[-700:])
for dr in ['portqa','demorun','audit2','spec2','manual-codefix']:
 fl=list(Path(dr).glob('*.json')); print(dr,len(fl),Counter(read(f).get('ok') for f in fl))
PY
curl -s http://127.0.0.1:8001/metrics | rg '^vllm:(kv_cache_usage_perc|num_requests_running|num_requests_waiting)\{' | head -7