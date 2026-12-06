python3 - <<'PY'
from pathlib import Path as P
p=next(P('cand').glob('*-portable/environment/work/archive/released.c.gz')).parents[3]
print(p,(p/'instruction.md').read_text()[:800])
for f in sorted((p/'environment/work').rglob('EXAMPLE.md'))[:1]:print(f.read_text()[:2300])
PY