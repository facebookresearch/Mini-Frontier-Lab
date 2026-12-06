cd /tmp/lab && python3 - <<'PY'
from sample import read,stats
from pathlib import Path
from collections import Counter
d=stats();print('actual',Counter(b for l in d.values() for k,b in l));print('new',Counter(read(f).get('fam') for f in Path('stats').glob('*.json')).most_common(12))
for dd in ['portqa','audit2','demorun']:
 j=[read(f) for f in Path(dd).glob('*.json')];print(dd,Counter(x.get('ok') for x in j))
for name in ['cparse','sql-recovery','campaign-auth','repo-author','release-review2','manual-codefix','evidence','failure-study','microcohort2','demo-fix']:
 print(name,(Path('logs')/name).read_text()[-160:])
print('current csource',sum(bool(read(f).get('c_source_solver')) for f in Path('stats').glob('*.json')))
print('neg public demos',[(f.stem,read(f).get('revision'),len(read(f)['cases'][0].get('edits',[]))) for f in Path('demorun').glob('*.json') if read(f).get('ok')==False][:12])
PY
ps -C python3 -o pid,cmd | rg -w 'demo_repair.py|curate.py'