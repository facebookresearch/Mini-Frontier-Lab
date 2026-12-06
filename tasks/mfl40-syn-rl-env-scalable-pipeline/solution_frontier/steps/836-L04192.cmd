python3 - <<'PY'
from pathlib import Path
from collections import Counter
from sample import stats,read
from pack import R
from datetime import datetime,timezone
z=stats();print(Counter(v for s in z.values() for _,v in s));
print([(p.parent.name,datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).time().isoformat(timespec='seconds'),read(p).get('category'),read(p).get('agent_exit')) for p in sorted((R/'studies').glob('s*/out/run/*/result.json'),key=lambda p:p.stat().st_mtime)[-3:]])
PY