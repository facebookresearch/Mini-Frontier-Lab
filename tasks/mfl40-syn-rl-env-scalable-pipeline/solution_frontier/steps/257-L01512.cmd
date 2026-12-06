python3 - <<'PY'
from sample import *
from collections import Counter
s=stats();print(Counter(b for v in s.values() for k,b in v));print([(n,v) for (n,h),v in s.items() if any(b=='F' for k,b in v)][:18]);print('families',Counter(read(v).get('fam') for v in (R/'stats').glob('*.json')).most_common(10));
PY
tail -3 logs/audit2; ls spec2 | wc -l; ls near | wc -l; rg 'issue|fixed' logs/manual-review | tail -3 | cut -c1-170