python3 - <<'PY'
from pathlib import Path as P
from sample import read
from collections import Counter
for dr in ['near','near2','nearq']:
 arr=[read(f) for f in P(dr).glob('*.json')]
 print(dr,len(arr),sum(x.get('same') is True for x in arr))
 for x in [v for v in arr if v.get('same')][:10]:print(x['a'],x['b'],str(x.get('why',''))[:105])
PY