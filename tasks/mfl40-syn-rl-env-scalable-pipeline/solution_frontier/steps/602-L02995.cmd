python3 - <<'PY'
import csv,collections,json
from pack import R
from sample import read,stats
from pathlib import Path as P
dd=[(p,read(R/'stats'/(p.name+'.json'))) for p in P('/app/output/tasks').iterdir() if p.is_dir()]
print(len(dd),collections.Counter(j.get('fam') for _,j in dd));print('valid',collections.Counter(q.get('ok') for q in (read(f) for f in P('crossqa').glob('*.json'))));print('q',collections.Counter(s for x in stats().values() for _,s in x))
PY
tail -n 3 logs/near-q; tail -n 3 logs/transfer; tail -n 3 logs/repo-independent
cat /sys/fs/cgroup/memory.events