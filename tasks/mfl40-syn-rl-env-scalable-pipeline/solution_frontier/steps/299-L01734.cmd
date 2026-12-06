python3 - <<'PY'
from sample import *
from collections import Counter
import statistics
for fam in ('ps','manual','archive','sqlvm','synth'):
 q=[]
 for f in (R/'studies').glob('s*/key.json'):
  for n,info in read(f).items():
   if read(R/'stats'/(n+'.json')).get('fam')!=fam:continue
   for t in (f.parent/'out/run').glob(n+'--seed-*/trajectory.json'):
    if t.with_name('result.json').exists():continue
    j=read(t);q.append((j.get('info',{}).get('model_stats',{}).get('api_calls',0),t.stat().st_size))
 if q:print(fam,len(q),'calls median,max',statistics.median(x for x,y in q),max(x for x,y in q),'largest trajectory bytes',max(y for x,y in q))
PY