cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
for p in Path('studies').glob('*/out/run/*/result.json'):
 r=read(p)
 if r.get('category')=='unresolved':
  print(r['task_id'],str(r['artifacts'])[:400],str(r.get('grade'))[-1600:]);print([f.name for f in p.parent.iterdir()])
PY
sed -n '246,266p' /app/harness/shared_harness/runner.py
cat /tmp/lab/logs/release-review2 | tail -2