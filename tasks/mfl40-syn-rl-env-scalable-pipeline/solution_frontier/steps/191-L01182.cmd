python3 - <<'PY'
from sample import *
from collections import Counter
r={}
for st in (R/'studies').glob('s*/key.json'):
 for n,inf in read(st).items():
  fam=read(R/'stats'/(n+'.json')).get('fam');d=st.parent/'out/run'/f'{n}--seed-1'
  if fam in ('sqlvm','ps','manual') and (d/'result.json').exists():r[n]=read(d/'result.json').get('category')
  if fam=='sqlvm' and (d/'traj.json').exists() and len(r)<4:print(n,[x.name for x in d.iterdir()]);r[n]='x'
print(Counter(r.values()),list(r.items())[:12])
PY
ls -l -d studies/s*/out/run/*sqlview* | head -3