python3 - <<'PY'
from pack import R
from sample import read
from collections import Counter
ps=[read(f) for f in (R/'sql-batches').glob('*/*/*json') if '.sql' not in f.name];print('full stress',Counter(j['origin'].split('-')[0] for j in ps if 'origin' in j));print('reference errors',[(str(f.relative_to(R)),f.read_text()[:110]) for f in (R/'sql-batches').glob('*/*/reference.error')]);print('Q',Counter(read(p).get('decision') for p in (R/'resolution').glob('*/*.json') if 'decision' in read(p)))
PY
rg '22:|23:|24:|25:' /tmp/lab/logs/stable* | tail -3; ls /tmp/lab/lineage-review/*/*.json | wc -l