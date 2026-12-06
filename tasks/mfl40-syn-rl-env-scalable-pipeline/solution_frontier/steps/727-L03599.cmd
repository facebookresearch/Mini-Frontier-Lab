python3 - <<'PY'
from pack import R
from sample import read
from pathlib import Path
n='step-ratio-optimizer-sqlview';h=read(R/'stats'/(n+'.json'))['hash'];print('h',h,'queued dirs',[x.name for x in (R/'sql-batches'/n).glob('*')]);print('ref',[(p.parent.name, len(read(p)['rows'])) for p in (R/'sql-batches'/n).glob('*/reference.json')]);print((R/'cand'/n/'tests/test.sh').read_text());
PY
cat logs/lineage-review | tail -4; cat /tmp/lab/sql-batches/step-ratio-optimizer-sqlview/*/partial-1.sql | head -12