python3 - <<'PY'
from pathlib import Path as P
from sample import read,stats
from collections import Counter
from select_rules import qverdict
import time
for d in ['crossqa','aged','fieldbook','repo-drafts','witness-check','near2','failure-study']:
 pat={'fieldbook':'*/ok.json','repo-drafts':'*/cases.py','witness-check':'*/*.json','failure-study':'*/*/*.json'}.get(d,'*.json');v=list(P(d).glob(pat));print(d,len(v),Counter(read(f).get('ok') for f in v if f.suffix=='.json'))
r=Counter(v for l in stats().values() for _,v in l);print(r)
print('selected',Counter(qverdict(p.name,read(P('stats')/(p.name+'.json'))['hash'])[0] for p in P('/app/output/tasks').iterdir()))
PY