python3 - <<'PY'
from sample import *
import collections
for d in ['confirm','spec2','near']:
 q=[read(f) for f in (R/d).glob('*.json')];print(d,len(q),collections.Counter((v.get('kind'),v.get('ok',v.get('same'))) for v in q))
PY