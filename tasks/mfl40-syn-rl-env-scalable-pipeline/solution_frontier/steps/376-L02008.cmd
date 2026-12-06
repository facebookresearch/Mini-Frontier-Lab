cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
for p in Path('studies').glob('*/out/run/*/result.json'):
 j=read(p)
 if j.get('category')=='unresolved':
  print(p.parent.name,j.keys());print(str(j)[:1250]);t=read(p.parent/'trajectory.json')
  for m in t.get('messages',[])[-3:]:
   print(m.get('role'),str(m.get('tool_calls') or m.get('content'))[:310])
PY
cat /tmp/lab/logs/demo-fix | tail -7; cat /tmp/lab/logs/stress-pack | tail -2