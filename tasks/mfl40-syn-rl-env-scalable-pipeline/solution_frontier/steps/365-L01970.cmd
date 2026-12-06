cd /tmp/lab && python3 - <<'PY'
from sample import stats,read
from pathlib import Path
for (n,h),vs in stats().items():
 if any(v=='F' for k,v in vs):
  print(n,h[:10],vs,read(Path('stats')/(n+'.json')).get('fam'), 'in output', (Path('/app/output/tasks')/n).is_dir())
PY
ls /tmp/lab/extra | rg '^campaign' | head -3
for file in /tmp/lab/adm/*at-scale*.json; do test ! -f "$file" || head -c 280 "$file"; done
cat /tmp/lab/logs/admit | tail -5