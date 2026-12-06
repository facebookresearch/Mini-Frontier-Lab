python3 - <<'PY'
from pathlib import Path
from sample import read
from pack import R,dg
O=Path('/app/output/tasks')
for p in sorted((R/'studies').glob('s*/out/run/*/result.json'),key=lambda p:p.stat().st_mtime)[-5:]:
 b=p.parents[3];n=p.parent.name.split('--seed')[0];j=read(p);k=read(b/'key.json').get(n,{});h=k.get('hash');v=O/n;print(p.parent.name,h[:9], 'current cand',read(R/'stats'/(n+'.json')).get('hash')==h,'frozen',v.is_dir() and dg(v)==h,'min',round(j['timings']['agent_seconds']/60,1),j['category'],j['agent_exit'])
PY