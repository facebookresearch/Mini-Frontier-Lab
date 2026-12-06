python3 - <<'PY'
from pathlib import Path as P
from collections import Counter,defaultdict
from sample import read,stats
import os,re,time
live=set();cmds=[]
for p in P('/proc').glob('[0-9]*'):
 try:z=(p/'cmdline').read_bytes().decode().split('\0')
 except:continue
 if 'shared_harness.runner' in z:
  wd=z[z.index('--output')+1];live.add(str(P(wd).parent.parent.name));cmds.append((p.name,wd))
m=Counter();fams=defaultdict(Counter);states=stats();old=[]
for f in P('studies').glob('s*/key.json'):
 for n,k in read(f).items():
  j=read(P('stats')/(n+'.json'));ff=j.get('fam','?')
  for seed in k.get('seeds',range(1,k['k']+1)):
   st=next((ss for se,ss in states.get((n,k['hash']),[]) if se==seed),None)
   if st=='O':
    yes=f.parent.name in live; m[yes]+=1;fams[ff][yes]+=1
    if not yes:old.append((time.time()-f.stat().st_mtime,ff,n,f.parent.name,seed))
print(len(live),'runner processes',len(cmds));print('open with live controller',m)
for ff,c in sorted(fams.items(),key=lambda x:-sum(x[1].values()))[:12]:print(ff,c)
print(sorted(old,reverse=True)[:6]);print(cmds[-1:] if cmds else 'none')
PY