python3 - <<'PY'
from pathlib import Path as P
import json,time,random
from sample import stats
s=stats();random.seed(76)
a=[]
for k in P('studies').glob('s*/key.json'):
 for n,j in json.loads(k.read_text()).items():
  for seed in j.get('seeds',range(1,j['k']+1)):
   if (seed,'O') not in s.get((n,j['hash']),[]):continue
   path=k.parent/'out/run'/f'{n}--seed-{seed}'
   a.append((time.time()-k.stat().st_mtime,path))
for age,d in random.sample(a,8):
 print(round(age/60,2),d.name,[(f.name,int(time.time()-f.stat().st_mtime),f.stat().st_size) for f in d.glob('*')][:8])
PY