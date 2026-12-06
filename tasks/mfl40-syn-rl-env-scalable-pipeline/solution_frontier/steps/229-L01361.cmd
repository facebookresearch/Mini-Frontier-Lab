python3 - <<'PY'
from sample import *
for (n,h),v in stats().items():
 if 'sqlview' not in n:continue
 for f in (R/'studies').glob('*/out/run/'+n+'--seed-1/trajectory.json'):
  j=read(f);ms=j.get('messages',[]);print(n,len(ms),[(x.get('role'),(x.get('content') or '')[:90]) for x in ms[-3:]]);break
 break
PY
cat /tmp/lab/synthc.py | sed -n '57,72p'; sed -n '36,54p' /tmp/lab/symengine.py; cat /tmp/lab/spec2/pg-restore-namespaces.json | head -c 1000