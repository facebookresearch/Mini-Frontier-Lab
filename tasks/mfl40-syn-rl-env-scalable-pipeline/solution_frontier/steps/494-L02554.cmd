python3 - <<'PY'
from pathlib import Path as P
import json
p=next(P('cand').glob('*-portable/environment/work/archive/released.c.gz')).parents[2];print(p)
print((p/'instruction.md').read_text()[:1100]);pub=p/'environment/work'
for f in sorted(pub.rglob('EXAMPLE.md'))[:1]:print(str(f),f.read_text()[:1600])
PY