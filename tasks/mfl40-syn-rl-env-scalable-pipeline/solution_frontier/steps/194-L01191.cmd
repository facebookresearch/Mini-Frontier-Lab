python3 - <<'PY'
from sample import *
from collections import Counter
print(Counter((json.loads(p.read_text())['state'],json.loads((R/'stats'/(p.parent.name+'.json')).read_text())['fam']) for p in (R/'blind').glob('*/*.json')).most_common(25))
PY