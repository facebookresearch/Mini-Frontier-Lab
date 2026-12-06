python3 - <<'PY'
import gzip,re
from pathlib import Path as P
p=next(P('/app/output/tasks').glob('*/environment/work/archive/released.c.gz'))
s=gzip.open(p,'rt',errors='replace').read()
print(p,len(s),s.count(' <<<<<<'),s.count('*/'))
for j in list(re.finditer(' <<<<<<',s))[:2]:print(s[j.start()-320:j.end()+130])
PY