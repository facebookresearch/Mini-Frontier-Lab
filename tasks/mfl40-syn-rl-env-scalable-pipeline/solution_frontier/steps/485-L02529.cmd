python3 - <<'PY'
import time
from pathlib import Path as P
for fld in ['near2','mechanisms','witness-check','aged']:
 print(fld,len(list(P(fld).rglob('*.json'))))
PY