python3 - <<'PY'
from sample import *
from collections import Counter,defaultdict
ss=stats();print(Counter(y for v in ss.values() for x,y in v));print([(n,v) for (n,h),v in ss.items() if any(y=='F' for x,y in v)][:40]);print('blind',Counter(read(f).get('state') for f in (R/'blind').glob('*/*.json')))
PY