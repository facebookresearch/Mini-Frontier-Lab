python3 - <<'PY'
from pathlib import Path as P
from sample import read,stats
from select_rules import qverdict
import collections
for f in ['archive','manual','scan','campaign-long','stress','repo','sqlvm','ps']:
 a=[(p.stem,read(p)) for p in P('stats').glob('*.json') if read(p).get('fam')==f];s=collections.Counter(qverdict(n,b['hash'])[0] for n,b in a)
 print(f,len(a),s)
PY