cd /tmp/lab && python3 - <<'PY'
from sample import stats,read
from pathlib import Path
from collections import Counter
d=stats();print(Counter(v for g in d.values() for _,v in g))
for folder in ['stress','scan','archive','repo','campaign','sqlvm']:
 n=[x for x in Path('stats').glob('*.json') if read(x).get('fam')==folder];print(folder,len(n),'admissions',sum(read(Path('adm')/q.name).get('hash')==read(q)['hash'] for q in n))
for a in ['microcohort','repo-author','repo-pack','campaign-ideas','campaign-auth','stress-pack','sqlvm','release-review','select-3','final-report']:
 print(a, (Path('logs')/a).read_text()[-190:])
print('demo',Counter(read(f).get('ok') for f in Path('demorun').glob('*.json')));print('issues',[(f.stem,[k for c in read(f)['cases'] for k in c['issues']][:1]) for f in Path('demorun').glob('*.json') if read(f).get('ok')==False][:9])
PY
curl -s http://127.0.0.1:8002/metrics | rg '^vllm:(num_requests_waiting|kv_cache_usage_perc)\{' | head -3