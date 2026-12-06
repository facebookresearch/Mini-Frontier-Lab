cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from author import deny
from sample import read,stats
from collections import Counter
import json
flag=[]
for dr in ['work','raw','cand','legacy_write','repo-drafts','archive','modules','campaign']:
 for p in Path(dr).glob('*'):
  idea=str(read(p).get('idea','')) if dr=='work' and p.suffix=='.info' else ''
  if deny.search(p.stem+' '+idea):flag.append((dr,p.name))
print('topic flags',flag)
for name in ['audit3','release-review2','cparse','build-cparse','sql-recovery','repo-author','campaign-auth','campaign-pack','failure-study','manual-codefix','demo-fix','microcohort2']:
 print(name,(Path('logs')/name).read_text()[-165:])
print('official',Counter(b for vs in stats().values() for k,b in vs))
print('neutral',len(list(Path('mechanisms').glob('*.json'))))
PY