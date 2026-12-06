python3 - <<'PY'
import json,random
from pathlib import Path as P
for family in ['archive','scan','ps','manual','campaign-long']:
 a=[p for p in P('/app/output/tasks').iterdir() if json.loads((P('stats')/(p.name+'.json')).read_text())['fam']==family]
 if a:
  p=sorted(a)[len(a)//2];print(p.name,(p/'instruction.md').read_text()[:1200])
PY