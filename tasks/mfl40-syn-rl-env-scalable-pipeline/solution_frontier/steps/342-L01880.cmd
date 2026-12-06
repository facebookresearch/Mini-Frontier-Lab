cd /tmp/lab && python3 - <<'PY'
from sample import stats
from collections import Counter
from pathlib import Path
r=stats();print(Counter(v for t in r.values() for _,v in t));print([(n,h[:5],v) for (n,h),v in r.items() if any(b=='F' for k,b in v)]);print(Path('logs/campaign-ideas').read_text()[-400:])
PY