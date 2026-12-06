python3 - <<'PY'
from pathlib import Path as P
from collections import Counter
from sample import read,stats
for d,pat in [('repo-drafts','*/cases.py'),('nearq','*.json'),('witness-check','*/*.json'),('aged','*.json'),('crossqa','*.json'),('coupled-study','*/certificate.json')]:
 a=[read(f) for f in P(d).glob(pat)];print(d,len(a),Counter(j.get('ok') for j in a) if d in ('aged','crossqa') else '')
print(Counter(v for a in stats().values() for _,v in a))
PY