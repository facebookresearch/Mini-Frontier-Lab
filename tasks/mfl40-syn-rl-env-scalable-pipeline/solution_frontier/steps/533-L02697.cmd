python3 - <<'PY'
from pathlib import Path as P
from sample import read
for f in P('crossqa').glob('*.json'):
 v=read(f)
 if not v.get('ok'):print(f.stem,[(i.get('kind'),str(i.get('requirement',''))[:200]) for i in v.get('issues',[])[:1]])
PY