cd /tmp/lab && python3 - <<'PY'
from sample import read,stats
from pathlib import Path
from collections import Counter
print('certs',Counter(x.get('ok') for p in Path('audit2').glob('*.json') for x in [read(p)]));print('portqa',len(list(Path('portqa').glob('*.json'))))
print('panel',Counter(j.get('group',j.get('fam')) for j in read(Path('panel.json')).values()))
print('history admissions',len(list(Path('checks').glob('*/check_results/*/task.json'))))
print('false public demo after fix',[(f.stem,[c['issues'][:1] for c in read(f)['cases'] if c['issues']][:1]) for f in Path('demorun').glob('*.json') if read(f).get('ok')==False][:5])
PY