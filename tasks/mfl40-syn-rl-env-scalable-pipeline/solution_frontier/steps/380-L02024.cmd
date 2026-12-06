cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
for p in Path('studies').glob('*/out/run/*/result.json'):
 j=read(p)
 if j.get('category')=='unresolved':
  for f in (p.parent/'verifier').rglob('*'):
   if f.is_file() and f.stat().st_size<150000:
    print(j['task_id'],f.name,f.read_text(errors='replace')[-790:])
PY
ls /tmp/lab/portqa | wc -l; ps -C python3 -o pid,etimes,cmd | awk 'length($0)<85 && $4=="-u"{print $0}' | tail -12