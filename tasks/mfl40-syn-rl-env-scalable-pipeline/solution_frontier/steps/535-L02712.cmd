sed -n '58,94p' near_mechanism.py; cat /tmp/lab/logs/repo-author | tail -4; cat /tmp/lab/CONTEXT.md 2>/dev/null | head -1
python3 - <<'PY'
from pathlib import Path as P
from sample import read,stats
from collections import Counter
for folder,pattern in [('fieldbook','*/ok.json'),('field-repair','*/metric.json'),('control-probe','*.json'),('long-campaign','*/exploration.json'),('crossqa','*.json'),('aged','*.json'),('repo-drafts','*/increment.py')]:
 a=list(P(folder).glob(pattern))
 if folder=='control-probe':print(folder,len(a),sum(read(f)['solved'] for f in a),sum(read(f)['total'] for f in a))
 else:print(folder,len(a))
PY