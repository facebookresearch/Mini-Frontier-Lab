python3 - <<'PY'
from pathlib import Path
from pack import R
from sample import read
from sampler_health import processes
from collections import Counter
import statistics,time
runner,launch=processes();p=[];no=0;recent=[];latest=0
for key in (R/'studies').glob('s*/key.json'):
 if key.parent.name not in runner|launch:continue
 for nm,info in read(key).items():
  for k in info.get('seeds',range(1,info['k']+1)):
   x=key.parent/'out/run'/f'{nm}--seed-{k}';traj=x/'trajectory.json'
   if (x/'result.json').exists():continue
   v=read(traj);ms=v.get('messages',[]);tools=[m for m in ms if m.get('tool_calls')];p.append((nm,len(tools),round((time.time()-key.stat().st_mtime)/60,1),len(ms)));no+=not traj.exists()
   if len(ms)>2:recent.append((time.time()-traj.stat().st_mtime)/60)
print('live',len(p),'no trajectory',no,'steps',min(v[1] for v in p),statistics.median(v[1] for v in p),max(v[1] for v in p),'median recent mtime ago',round(statistics.median(recent),1),'range', sorted(p,key=lambda t:-t[1])[:9]); print('document states',Counter(read(f).get('category') for f in (R/'studies').glob('*/out/run/*/result.json')))
PY
cat logs/repo-guardfix; tail -4 logs/lineage-review; tail -3 logs/learner-transfer