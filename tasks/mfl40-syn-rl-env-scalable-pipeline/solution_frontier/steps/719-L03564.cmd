tail -5 logs/sql-batch-study; tail -7 logs/lineage-review; tail -5 logs/wrapper-proof; ls -t logs/curate-refresh* | head -1 | xargs tail -4; ls -t logs/lineage* | head -3; cat logs/raft-audit-fix; python3 - <<'PY'
from pack import R
from sample import read,stats
from collections import Counter
from pathlib import Path
for n in ['raft-checkpoint-replay','difference-cursors-release-repair']:
 s=read(R/'stats'/(n+'.json'));a=read(R/'adm'/(n+'.json'));print(n,a.get('hash')==s['hash'],a.get('ok'))
print('samples',Counter(v for rr in stats().values() for _,v in rr));print('sqlbatch',len(list((R/'sql-batches').glob('*/*/*.json'))));print('lineage',len(list((R/'lineage-review').glob('*/*.json'))))
PY