cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import stats,read
from collections import Counter
s=stats();print('global',Counter(b for v in s.values() for k,b in v));print('panel',len(read(Path('panel.json'))));print('demos',Counter(read(f).get('ok') for f in Path('demorun').glob('*.json')))
print('releng',len(list(Path('extra').glob('releng*'))),sum(read(f).get('fam')=='releng' for f in Path('work').glob('*.info')))
PY