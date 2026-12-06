python3 - <<'PY'
from pack import R
from sample import read,stats
from pathlib import Path
from collections import Counter
from select_rules import qverdict
ps=[read(f) for f in (R/'sql-batches').glob('*/*/*.json') if f.name!='separation.json'];bad={j['task'] for j in ps if j.get('origin')=='reference' and any(x['status'] in ('answer','producer') for x in j['rows'])};print('bad ref',len(bad),bad);print('separations',[(f.parent.parent.name,read(f)['new_batches']) for f in (R/'sql-batches').glob('*/*/separation.json')]);cur={p.name for p in Path('/app/output/tasks').iterdir() if p.is_dir()};print('bad same-name in output?',bad&cur);print('actual',Counter(s for v in stats().values() for _,s in v));print('portfolio',Counter(read(R/'stats'/(n+'.json')).get('fam') for n in cur));print('ready',[(n,qverdict(n,read(R/'stats'/(n+'.json'))['hash'])[0]) for n in ['raft-checkpoint-replay','difference-cursors-release-repair']]);print('cost',sum(f.stat().st_size for f in (R/'lineage').glob('*/*.json')))
PY