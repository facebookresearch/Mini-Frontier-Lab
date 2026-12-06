cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read,stats
for f in Path('audit2').glob('*.json'):
 v=read(f)
 if v.get('ok')==False:
  print(f.stem,[(q.get('kind'),str(q.get('requirement',''))[:230],str(q.get('where',''))[:160]) for q in v.get('issues',[])][:3])
print('failed official attempts',[(n,vs) for (n,h),vs in stats().items() if any(v=='F' for k,v in vs)])
PY
cat /tmp/lab/scan_book.py /tmp/lab/scan_scope.py 2>/dev/null | head -85; cat /tmp/lab/scan_verify.tpl; cat /tmp/lab/logs/demo-fix | tail -5