cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
import collections,random
data=collections.defaultdict(list)
for f in Path('studies').glob('*/out/run/*/trajectory.json'):
 n=f.parent.name.split('--seed')[0];st=read(Path('stats')/(n+'.json'));d=read(f);ms=d.get('messages',d.get('trajectory',[]))
 if not(f.parent/'result.json').exists(): data[st.get('fam')].append((len(ms),f))
for k in ('archive','manual','synth','sqlvm','scan','ps'):
 l=sorted(data[k],reverse=True);print(k,len(l),[(t,x.parent.name) for t,x in l[:2]])
 if l:
  d=read(l[0][1]);print(str(list(d))[:200]); 
  for m in d.get('messages',[])[-2:]:
   print(m.get('role'),str((m.get('tool_calls') or m.get('content') or ''))[:240])
PY