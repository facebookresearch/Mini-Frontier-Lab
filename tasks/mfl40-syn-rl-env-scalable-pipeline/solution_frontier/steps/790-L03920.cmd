python3 - <<'PY'
from pathlib import Path
from pack import R
from sample import read
from collections import Counter
O=Path('/app/output/tasks')
c=Counter();bad=[]
for p in O.iterdir():
 if not p.is_dir():continue
 a=read(R/'adm'/(p.name+'.json'));d=R/'checks'/a.get('batch','')/'check_results';j=read(d/p.name/'task.json');v=(d/'format.jsonl').is_file() and bool(j.get('admitted')) and a.get('hash')==j.get('task_sha256')
 c[v]+=1
 if not v:bad.append((p.name,a.get('batch')))
print(c,bad[:10])
PY