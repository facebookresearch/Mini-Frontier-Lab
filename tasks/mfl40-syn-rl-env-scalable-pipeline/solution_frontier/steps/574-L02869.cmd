ls /tmp/lab/logs/fieldbook; rg -n 'shlex|def .*compare|cmp' /tmp/lab/compat_observe.py; python3 - <<'PY'
from pathlib import Path as P
from sample import read
from collections import Counter
for d in ['crossqa','nearq','audit2','resolution']:
 a=[read(f) for f in P(d).rglob('*.json')];print(d,Counter(j.get('decision',j.get('ok',j.get('same'))) for j in a))
PY