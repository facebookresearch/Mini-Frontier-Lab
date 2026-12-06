tail -n 10 logs/durable-cohort; tail -n 3 logs/near-q; python3 - <<'PY'
import json,collections
from pathlib import Path as P
for k,pat in [('repo-drafts','*/cases.py'),('crossqa','*.json'),('fieldbook','*/ok.json'),('nearq','*.json'),('witness-check','*/*.json')]:
 q=list(P(k).glob(pat));print(k,len(q),collections.Counter(json.loads(f.read_text()).get('same') for f in q if k=='nearq'))
PY