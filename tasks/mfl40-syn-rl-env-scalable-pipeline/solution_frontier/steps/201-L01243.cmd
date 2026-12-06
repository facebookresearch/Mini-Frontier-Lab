python3 - <<'PY'
from sample import *
from collections import Counter
q=stats();print(Counter(b for r in q.values() for k,b in r));print([(n,v) for (n,h),v in q.items() if any(y=='F' for x,y in v)][:17]);
for typ in ['manual','ps','sqlvm']:
 out=[]
 for key in (R/'studies').glob('*/key.json'):
  for n,i in read(key).items():
   if read(R/'stats'/(n+'.json')).get('fam')!=typ:continue
   for t in (key.parent/'out/run').glob(n+'--seed-*/trajectory.json'):
    if t.with_name('result.json').exists():continue
    v=read(t);out.append((len(v.get('messages',[])),t.stat().st_size,n))
 print(typ,len(out),sorted(out,reverse=True)[:3])
PY