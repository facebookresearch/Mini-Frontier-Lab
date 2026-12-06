python3 - <<'PY'
from sample import stats
from collections import Counter
s=stats();print(Counter(t for a in s.values() for _,t in a));print([(n,h[:9],a) for (n,h),a in s.items() if any(t=='F' for _,t in a)])
PY