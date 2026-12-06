python3 - <<'PY'
from pathlib import Path
import json,collections
R=Path('/tmp/lab')
for dr,ptn in [('legacy_write','*/method'),('transfer','**/*.json'),('field-profiles','*/**.json'),('repo-recovery','*/*json'),('coupled-study','*/certificate.json'),('scope','*.json'),('partial-replay','*/*/*.json'),('aged','*.json')]:
 files=list((R/dr).glob(ptn));print(dr,len(files));
 for x in files[:1]:print(x.relative_to(R),x.read_text()[:800])
PY
cat /tmp/lab/runner-health/current; cat /tmp/lab/logs/curate-refresh-060836 | tail -8; ls /tmp/lab/tmp | rg '^release-' | head