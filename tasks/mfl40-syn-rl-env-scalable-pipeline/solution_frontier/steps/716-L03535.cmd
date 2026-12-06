python3 - <<'PY'
from pack import R
from sample import read,stats
from collections import Counter
v=[read(f) for f in (R/'structural-cores').glob('*.json')];print('clusters',len(v[0]['clusters']) if v else '-');print('qwen',Counter(s for vs in stats().values() for k,s in vs));print('lineage review',len(list((R/'lineage-review').glob('*/*.json'))));print('statuses',Counter((j['family'],j['status']) for p in (R/'wrapper-proof').glob('*/*.json') for j in [read(p)]))
PY
python3 validate_final.py | tail -1