python3 - <<'PY'
from pathlib import Path as P
from sample import read,stats
from collections import Counter
for d,pat in [('partial-replay','*/*/*.json'),('scope','*.json'),('coupled-study','*/certificate.json'),('field-profiles','*/qualified.json'),('repo-recovery','*/*/workflow.json'),('artifact-transfer','*.json'),('crossqa','*.json'),('aged','*.json')]:
 a=[read(f) for f in P(d).glob(pat)];print(d,len(a),Counter(o.get('state',o.get('artifact_replay',o.get('ok',''))) for o in a))
print(Counter(v for vs in stats().values() for _,v in vs))
PY
tail -n 4 logs/repo-recovery; cat logs/sampler-health | tail -2