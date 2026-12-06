python3 - <<'PY'
from collections import Counter
from pack import R
from sample import read,stats
v=stats();print(Counter(s for vs in v.values() for k,s in vs));print([(k[0],k[1][:8],i) for k,vs in v.items() for i,s in vs if s=='F']);print('missing hash counts',len([p for p in (R/'stats').glob('*.json') if not (R/'adm'/p.name).is_file()]))
PY