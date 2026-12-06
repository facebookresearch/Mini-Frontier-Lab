python3 - <<'PY'
from pathlib import Path as P
from sample import read,stats
from collections import Counter
for d,pat in [('partial-replay','*/*/*.json'),('scope','*.json'),('coupled-study','*/certificate.json'),('field-profiles','*/arcs.json'),('repo-drafts','*/cases.py'),('nearq','*.json')]:
 a=[read(x) for x in P(d).glob(pat)];print(d,len(a),Counter(y.get('state',y.get('same','')) for y in a).most_common(4))
print(Counter(s for l in stats().values() for _,s in l))
PY
tail -n 4 logs/partial-replay; tail -n 4 logs/field-profiles; tail -n 3 logs/repo-pack; tail -n 2 logs/age-recheck