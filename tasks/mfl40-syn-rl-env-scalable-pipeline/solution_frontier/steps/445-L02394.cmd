cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from collections import Counter,defaultdict
c=defaultdict(Counter)
for w in Path('legacy_write').iterdir():
 if (w/'program.py').is_file():
  m=(w/'method').read_text().strip();c[m].update(complete=1,fixtures=int((w/'cases.py').is_file()),harvest=int((Path('legacy_parents')/w.name).is_dir()),archives=int((Path('cand')/(w.name+'-portable')).is_dir()),failed=int((w/'error').is_file()))
print(dict(c))
l=[(w.name,(w/'error').read_text()[-250:].replace('\n',' ')) for w in Path('legacy_write').iterdir() if (w/'error').is_file() and not (Path('legacy_parents')/w.name).is_dir()]
print('active errors',len(l));print(l[:12])
from sample import read
print('long bench',[(p.parent.name,sum(not q['found'] for q in read(p,[]))) for p in Path('long-campaign').glob('*/exploration.json')][:10])
PY
ls -ld /app/output/tasks; ls /tmp/lab/portqa | wc -l; tail -1 /tmp/lab/logs/evidence