python3 - <<'PY'
from sample import read
from pathlib import Path as P
from collections import Counter
xs=[(p.stem,read(p)) for p in P('crossqa').glob('*.json')];print(Counter(v['ok'] for n,v in xs))
for n,v in xs:
 if v['ok']==False:print(n,[(x['kind'],str(x['requirement'])[:310]) for x in v['issues'][:1]])
PY
cat cand/rope-graphemes-portable/environment/work/EXAMPLE.md | head -85