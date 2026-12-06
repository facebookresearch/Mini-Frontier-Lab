tail -4 logs/qa; python3 - <<'PY'
from sample import *
from collections import Counter
v=[read(f) for f in (R/'spec2').glob('*.json')];print('manual forensic',len(v),Counter(x.get('ok') for x in v));
for f in list((R/'spec2').glob('*.json'))[:3]:
 j=read(f);print(f.stem,j['issues'][:1])
PY
rg 'calculate|overturn' /tmp/lab/logs/confirm | tail -1 | cut -c1-250