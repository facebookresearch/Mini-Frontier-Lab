python3 - <<'PY'
from pathlib import Path as P
from collections import Counter
import json,random,time
for fld in ['crossqa','fieldbook','repo-drafts','long-campaign','witness-check','aged','near2','from-c','sql-recovery']:
 v=list(P(fld).rglob('*'));a=[p for p in v if p.is_file()];print(fld,len(a),Counter(p.name if len(p.name)<30 else p.suffix for p in a).most_common(5))
for f in list(P('crossqa').glob('*.json')):
 j=json.loads(f.read_text())
 if not j['ok']:print('crossqa first negative',f.stem,str(j['issues'])[:650]);break
PY