python3 - <<'PY'
from sample import *
from collections import Counter
s=stats();print(Counter(b for l in s.values() for k,b in l));print([(n,x) for (n,h),x in s.items() if any(v=='F' for k,v in x)][:18]);print('direct one shot',Counter(read(f)['state'] for f in (R/'blind').glob('*/*.json')))
PY
cat build-xml/Dockerfile; rg 'TypeError|Unsupported' err/*.txt -l | wc -l