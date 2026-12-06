cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read,stats
from collections import Counter, defaultdict
import json
z=stats();print('attempts',Counter(v for g in z.values() for k,v in g))
for dr in ['qa','confirm','spec2','audit2','probe','adm','rank','resolution','near','learner','stats','archive-guides','additional','campaign','stress','blind','legacy_write']:
 d=Path(dr);files=list(d.glob('*.json')) if dr not in ('resolution','learner','archive-guides','additional','stress','campaign','blind','legacy_write') else list(d.glob('*/*'))
 print(dr,len(files),[(f.name,list(read(f))[:11]) for f in files[:2] if f.is_file()] )
for fam in ['archive','sqlvm','manual','scan','campaign','stress']:
 f=next((f for f in Path('stats').glob('*.json') if read(f).get('fam')==fam),None)
 if f:print(f,f.read_text()[:1000])
for x in ['archive','archive-docs','releng-mod','coverage','sqlvm','campaign-auth','stress-pack','split-legacy','learner','ranksample-2','scheduling-3','select-2','audit2','new-cases']:
 print(x, '\n'.join((Path('logs')/x).read_text().splitlines()[-2:])[:460])
PY