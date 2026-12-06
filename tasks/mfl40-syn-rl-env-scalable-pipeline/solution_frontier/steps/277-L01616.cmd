python3 - <<'PY'
from sample import *
from collections import Counter
s=stats();print(Counter(b for v in s.values() for k,b in v));print([(n,v) for (n,h),v in s.items() if any(b=='F' for k,b in v)][:18]);print('families',Counter(read(Path('/tmp/lab/stats')/(n.name+'.json')).get('fam') for n in Path('/app/output/tasks').iterdir() if n.is_dir()))
PY
ls near | wc -l; tail -4 logs/archive; tail -4 logs/resolve2; cat /tmp/lab/qa/bitplane-stencil.json | head -c 250