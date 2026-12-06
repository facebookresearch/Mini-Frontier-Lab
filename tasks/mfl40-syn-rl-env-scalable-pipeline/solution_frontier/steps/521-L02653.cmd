python3 - <<'PY'
import collections,json,os
from pathlib import Path as P
a=collections.defaultdict(collections.Counter)
for p in P('legacy_write').iterdir():
 m=(p/'method').read_text().strip() if (p/'method').exists() else '?';a[m]['directories']+=1
 for f in p.iterdir():a[m][f.name.split('.')[0]]+=1
 if (P('legacy_parents')/p.name).exists():a[m]['harvested']+=1
 if (P('cand')/(p.name+'-portable')).exists():a[m]['native-port']+=1
for k,v in a.items():print(k,v)
print('Four seed panel groups',collections.Counter(i.get('group',i.get('fam')) for i in json.loads(P('panel.json').read_text()).values()))
PY