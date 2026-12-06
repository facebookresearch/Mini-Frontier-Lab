cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
for p in Path('stress').glob('*/*.cert'):
 j=read(p);print(p.parent.name,j['maximum'],j['slow'],max(x['base'] for x in j['main']),max(x['fast'] for x in j['main']))
PY
df -h /var/lib/docker | tail -1