python3 - <<'PY'
from pathlib import Path as P
from sample import stats,read
import collections
s=stats()
a=[]
for f in P('studies').glob('s*/key.json'):
 for n,v in read(f).items():
  if not n.endswith('-portable'):continue
  for k,ss in s.get((n,v['hash']),[]):
   if k not in v.get('seeds',range(1,v['k']+1)):continue
   j=read(f.parent/'out/run'/f'{n}--seed-{k}'/'trajectory.json')
   m=j.get('messages',[]);a.append((len(m),n,k,m[-1] if m else {}))
for cnt,n,k,m in sorted(a,key=lambda s:-s[0])[:6]:
 print(cnt,n,k,m.get('role',''),str(m.get('content',''))[-330:])
PY