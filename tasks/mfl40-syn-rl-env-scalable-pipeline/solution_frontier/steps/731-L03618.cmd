python3 - <<'PY'
from pack import R
from sample import read,stats
from collections import Counter
r=[];z=Counter();fails={}
for p in (R/'sql-batches').glob('*/*/*.json'):
 j=read(p)
 if not j.get('origin'):continue
 for w in j['rows']:
  k=(j['origin'].split('-')[0],w['status']);z[k]+=1
  if w['status'] not in ('limit','pass'):fails[j['task'],j['origin']]=w['diagnostic']
print(z, fails);print('review',Counter(j.get('fully_refuted') for q in (R/'lineage-review').glob('*/*.json') for j in [read(q)]));print('latest sample',Counter(b for l in stats().values() for k,b in l))
PY
cat logs/sql-batch-attach | tail -4; cat /tmp/lab/runner-health/current; rg '^\| TOTAL' /var/log/rsi/research/FINAL-MEASUREMENTS.md