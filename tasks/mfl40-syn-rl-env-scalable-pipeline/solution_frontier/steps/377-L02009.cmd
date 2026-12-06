cd /tmp/lab && python3 - <<'PY'
from sample import read
from pathlib import Path
from collections import Counter
print('Cores',len({read(f).get('core',f.stem) for f in Path('stats').glob('*.json')}));print('done started',Counter(x.get('fam') for x in read(Path('panel.json')).values()));print('archive writes',sum(1 for _ in Path('legacy_write').glob('*/program.py')))
PY
cat /tmp/lab/logs/manual-review | tail -2; tail -2 /tmp/lab/logs/near; python3 /opt/rsi/check_submission.py | tail -1