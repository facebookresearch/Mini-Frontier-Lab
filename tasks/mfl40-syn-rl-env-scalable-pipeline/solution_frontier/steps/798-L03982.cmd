python3 - <<'PY'
from sample import stats,read
from collections import Counter
from pathlib import Path
from pack import dg
s=stats();print(Counter(t for a in s.values() for _,t in a));print([(r.name, read(r).get('category'),read(r).get('agent_exit')) for r in sorted(Path('studies').glob('s*/out/run/*/result.json'),key=lambda p:p.stat().st_mtime)[-2:]]);print([(k[0],k[1][:9],b) for k,b in s.items() if any(t in ('S','F') for _,t in b) and (p:=Path('/app/output/tasks')/k[0]).is_dir() and dg(p)==k[1]])
PY