python3 - <<'PY'
from pathlib import Path as P
from sample import read
from collections import defaultdict,Counter
p=defaultdict(Counter)
for f in P('transfer').glob('*.json'):
 a=read(f);p[a.get('group')][a.get('passed','other')]+=1
print(dict(p))
PY
tail -n 3 logs/durable-cohort; tail -n 2 logs/field-profiles; cat logs/admission-supervisor