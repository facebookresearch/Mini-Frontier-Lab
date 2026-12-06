python3 - <<'PY'
from pathlib import Path as P
from sample import read,stats
from collections import Counter
a=Counter(st for v in stats().values() for _,st in v)
print(a)
for dr,pat in [('repo-recovery','*/*/workflow.json'),('repo-drafts','*/pack.error'),('scope','*.json'),('partial-replay','*/*/*.json'),('field-profiles','*/qualified.json'),('sql-recovery','*/written.sql'),('nearq','*.json'),('arch-match','*/*.json')]:
 r=[read(f) for f in P(dr).glob(pat)]; print(dr,len(r),Counter(z.get('state',z.get('same','')) for z in r).most_common(3))
PY
cat /tmp/lab/logs/durable-cohort | tail -4; cat /tmp/lab/logs/sampler-health | tail -2