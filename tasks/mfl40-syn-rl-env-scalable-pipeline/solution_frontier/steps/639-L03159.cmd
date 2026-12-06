python3 - <<'PY'
from pathlib import Path
from collections import Counter
R=Path('/tmp/lab');import json
for dr,pat in [('field-profiles','*/arcs.json'),('repo-recovery','*/*json'),('coupled-study','*/certificate.json'),('scope','*.json'),('partial-replay','*/*/*.json'),('aged','*.json'),('long-campaign','*/exploration.json'),('fieldbook','*/*json'),('from-c','*/evidence.json'),('repo-drafts','*/commands.json')]:
 fs=list((R/dr).glob(pat));print(dr,len(fs),'sample:',fs[0].read_text()[:380] if fs else 'none')
PY
ls /tmp/lab/transfer /tmp/lab/repo-recovery | tail -6