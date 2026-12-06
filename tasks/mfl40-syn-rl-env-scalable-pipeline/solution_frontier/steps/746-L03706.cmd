python3 - <<'PY'
from pack import R
from sample import stats,read
from collections import Counter
s=stats();print(Counter(v for a in s.values() for _,v in a));print('partial final',Counter(j.get('state') for q in (R/'partial-replay').glob('*/*/*.json') for j in [read(q)]));print('native',Counter((read(p).get('regenerated_c_is_public'),read(p).get('recompiled_binary_is_public')) for p in (R/'lineage').glob('*/*.json') if p.parent.name!='compiles'));print('qa',Counter(read(p).get('fully_refuted') for p in (R/'lineage-review').glob('*/*.json')))
PY