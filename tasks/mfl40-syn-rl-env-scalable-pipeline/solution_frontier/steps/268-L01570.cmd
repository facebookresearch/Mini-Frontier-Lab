python3 - <<'PY'
from sample import *
from collections import Counter
s=stats();print(Counter(b for v in s.values() for k,b in v)); print([(n,v) for (n,h),v in s.items() if any(b=='F' for k,b in v)][:14]); print(Counter(read(R/'stats'/(n+'.json')).get('fam') for (n,h),v in s.items() if any(b=='O' for k,b in v)))
PY
ls -U /app/output/tasks | wc -l; wc -c /var/log/rsi/research/measurements.jsonl; rg -l 'extended' stats/*.json | wc -l; rg -l 'archive_docs' stats/*.json | wc -l