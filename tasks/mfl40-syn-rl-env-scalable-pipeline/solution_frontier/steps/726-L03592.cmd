python3 - <<'PY'
from pack import R
from sample import read
from collections import Counter
for f in (R/'sql-batches').glob('*/*/*.json'):
 j=read(f);g=[r for r in j['rows'] if r['status'] not in ('pass','limit')]
 if g:print(j['task'],j['origin'],len(g),g[0]['diagnostic'],g[0]['i'])
PY
cat /tmp/lab/cand/step-ratio-optimizer-sqlview/instruction.md | tail -5; head -18 /tmp/lab/cand/step-ratio-optimizer-sqlview/solution/solve.sh; cat /tmp/lab/logs/lineage-review | tail -3; cat /tmp/lab/runner-health/current