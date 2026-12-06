python3 - <<'PY'
from sample import *
from collections import Counter,defaultdict
from select_rules import qverdict
t=defaultdict(Counter)
for (n,h),vs in stats().items():t[read(R/'stats'/(n+'.json')).get('fam')].update(b for k,b in vs)
print({x:dict(v) for x,v in t.items() if x in ('sqlvm','archive','ps','manual','synth','bridge','xslt')})
print('core phases',[(typ,len(list((R/typ).glob('*.json')))) for typ in ('qa','adm','audit2','spec2','stats')])
PY
ls -U /tmp/lab/extra | rg '^releng' | wc -l
du -sh /tmp/lab/split_legacy.py
