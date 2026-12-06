python3 - <<'PY'
from pathlib import Path as P
import json,time
from sample import read
from collections import Counter
fits=[]
for f in P('studies').glob('s*/key.json'):
 if (f.parent/'sample.log').exists() and any(n.endswith('-portable') for n in read(f)):
  t=f.parent/'sample.log';fits.append((t.stat().st_mtime,t))
for _,t in sorted(fits)[:2]+sorted(fits)[-2:]:
 print(str(t),time.time()-t.stat().st_mtime,t.read_text(errors='replace')[-850:])
PY