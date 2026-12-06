cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read,stats
from collections import Counter
for k in ['control-baselines','campaign-auth','campaign-pack2','cparse2','manual-codefix','failure-study','demo-fix2','repo-author','repo-pack','long-plan','sql-recovery','near2','witness']:
 print(k,(Path('logs')/k).read_text()[-145:])
x=[read(p) for p in Path('control-probe').glob('*.json')];print('baseline',len(x),sum(q['solved'] for q in x),sum(q['total'] for q in x))
zs=stats();print('official',Counter(b for vs in zs.values() for _,b in vs))
print('archive pending',len([p for p in Path('archive').glob('*/error')]),len(list(Path('legacy_write').glob('*/error'))))
print('latest F:',[(n,vs) for (n,h),vs in zs.items() if any(b=='F' for k,b in vs)][-8:])
print('new corp',len(list(Path('repo-drafts').glob('*/increment.py'))),len(list(Path('repo-drafts').glob('*/cases.py'))))
PY
tail -1 /tmp/lab/logs/final-report