python3 - <<'PY'
from pathlib import Path
from sample import read
z=next(p for p in sorted(Path('studies').glob('s*/out/run/*--seed-*')) if p.is_dir() and not (p/'result.json').exists() and list(p.glob('*traj*')))
print(z,[x.name for x in z.iterdir()]);a=next(z.glob('*traj*'));print(a.name,a.stat().st_size)
if a.is_file():
 j=read(a);print(type(j),[x for x in j] if isinstance(j,dict) else len(j)); m=j.get('messages',[]) if isinstance(j,dict) else [];print(len(m),[(x.get('role'),list(x.keys())) for x in m[:5]])
PY