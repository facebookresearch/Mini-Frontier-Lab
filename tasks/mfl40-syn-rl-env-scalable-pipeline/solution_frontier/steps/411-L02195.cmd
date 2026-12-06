cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
for p in list(Path('cand').glob('*commission/environment/work/readback.c'))[1:3]:
 s=p.read_text();print(s[s.index('word measurement'):][:2100])
PY
cat /tmp/lab/logs/raft-fix; cat /tmp/lab/logs/microcohort2 | tail -2; tail -2 /tmp/lab/logs/audit3