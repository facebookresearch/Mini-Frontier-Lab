python3 - <<'PY'
from pathlib import Path as P
from sample import read
from collections import Counter
a=[(p,read(p)) for p in P('witness-check').glob('*/*.json')]
print(Counter((j.get('state'),j.get('decision')) for _,j in a))
for p,j in a:
 if j.get('state')!='no_witness':print(p.parent.name,j.get('state'),str(j.get('error',''))[:70])
PY