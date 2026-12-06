python3 - <<'PY'
from pathlib import Path
import re,hashlib,difflib,ast
from pack import R
from sample import read
for w in (R/'profile-recovery').glob('*/*'):
 p=R/'cand'/w.parent.name;f=p/'environment/work/profiles.py';g=p/'tests/spec/profiles.py';s=f.read_text();m=re.search(r'(?m)^def make\((\w+),\s*(\w+)\)\s*:',s);h=read(R/'stats'/(p.name+'.json'))['hash']
 print(p.name,'same',f.read_bytes()==g.read_bytes(),'strip',s.strip()==g.read_text().strip(),'sig',m and m[0], 'error',repr((w/'error').read_text()) if (w/'error').exists() else 'running',h==w.name)
 if s.strip()!=g.read_text().strip():print('\n'.join(list(difflib.unified_diff(s.splitlines(),g.read_text().splitlines()))[:12]))
PY
ls sql-batches/step-ratio-optimizer-sqlview/*/; head -12 logs/sql-batch-attach; rg -n 'get\(|enum|flag' /tmp/lab/scope_probe.py | tail -2; cat /tmp/lab/logs/repo-guardfix | tail -1