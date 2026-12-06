python3 - <<'PY'
from pack import R
from sample import read
from pathlib import Path
from collections import Counter
cs=[]
for p in Path('/app/output/tasks').iterdir():
 j=read(R/'stats'/(p.name+'.json'))
 if j.get('fam')=='manual':cs.append(p.name)
print(len(cs),cs[:32]);n=cs[0];data=read(R/'cards'/(n+'.json'),[]);print(n,data[0]['steps'][0] if data else {})
PY
cat /tmp/lab/symengine.py | head -4; cat /tmp/lab/logs/sql-batch-attach; cat /tmp/lab/logs/lineage-review | tail -3