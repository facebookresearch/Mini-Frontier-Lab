python3 - <<'PY'
from pathlib import Path as P
from sample import read
from collections import defaultdict, Counter
ds=defaultdict(list)
for j in P('checks').glob('*/check_results/*/task.json'):
 v=read(j);ds[j.parent.name,v.get('task_sha256','')].append(v)
print('total unique',len(ds))
for (n,h),z in ds.items():
 if {x.get('admitted') for x in z}=={False,True}:print('conflict',n,[[x.get('oracle'),x.get('nop'),x.get('regrade'),x.get('errors')] for x in z if not x.get('admitted')][:1])
PY