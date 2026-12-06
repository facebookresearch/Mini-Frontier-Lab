python3 - <<'PY'
from pathlib import Path as P
import json
p=next(P('cand').glob('*-portable/environment/work/archive/released.c.gz')).parents[3]
print((p/'instruction.md').read_text())
print((p/'tests/verify.py').read_text().split('def main')[1][:850])
PY