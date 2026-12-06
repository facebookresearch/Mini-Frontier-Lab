python3 - <<'PY'
from pathlib import Path as P
from sample import read,stats
from collections import Counter,defaultdict
import json,time
ss=stats();fam=defaultdict(list)
for f in P('studies').glob('s*/key.json'):
 for n,j in read(f).items():
  for k in j.get('seeds',range(1,j['k']+1)):
   if (k,'O') in ss[(n,j['hash'])]:
    q=f.parent/'out/run'/f'{n}--seed-{k}'/'trajectory.json'
    if q.exists():fam[read(P('stats')/(n+'.json')).get('fam','?')].append((len(read(q).get('messages',[])),int(time.time()-q.stat().st_mtime)))
for fm,a in sorted(fam.items(),key=lambda z:-len(z[1]))[:15]:print(fm,len(a),'max messages',max(m for m,_ in a),'update < 3min',sum(age<180 for m,age in a),'stale>30m',sum(age>1800 for m,age in a))
PY