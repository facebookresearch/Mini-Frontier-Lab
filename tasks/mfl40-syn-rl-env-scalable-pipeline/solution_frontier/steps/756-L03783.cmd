python3 - <<'PY'
from pathlib import Path
from pack import R
from sample import read,stats
from collections import Counter
from select_rules import qverdict
for n in ['step-ratio-optimizer-sqlview','difference-cursors-release-repair','raft-checkpoint-replay']:
 s=read(R/'stats'/(n+'.json'));print(n,qverdict(n,s['hash'])[0],Path('/app/output/tasks',n).is_dir())
print('incoming',Counter(read(p).get('verdict') for p in (R/'diagnostic-crosswalk').glob('*/*/review.json')));print('learner',Counter(b for l in stats().values() for k,b in l));print('subgroup',len(list((R/'sql-batches').glob('*/*/separation.json'))),len(list((R/'profile-recovery').glob('*/*/results.json'))));print('latest',[(f.parent.name,read(f)['category']) for f in sorted((R/'studies').glob('*/out/run/*/result.json'), key=lambda f:f.stat().st_mtime,reverse=True)[:4]])
PY