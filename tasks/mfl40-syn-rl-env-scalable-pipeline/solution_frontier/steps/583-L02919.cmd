python3 - <<'PY'
from pathlib import Path as P
from sample import stats,read
from collections import Counter
s=stats();print(Counter(v for a in s.values() for _,v in a))
print('scripts',Counter(read(j).get('fam') for j in P('stats').glob('*.json')).most_common(5))
PY