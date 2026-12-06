python3 - <<'PY'
from pathlib import Path as P
import collections,json,time
a=sorted(P('runner-health').glob('*.json'),key=lambda p:-p.stat().st_mtime)
for p in a[:10]:
 nm=p.stem;j=json.loads((P('studies')/nm/'key.json').read_text());print(nm, list(j)[:1], next(iter(j.values())).get('route','default'),round((time.time()-(P('studies')/nm/'key.json').stat().st_mtime)/60,1),round((time.time()-p.stat().st_mtime)/60,1))
PY