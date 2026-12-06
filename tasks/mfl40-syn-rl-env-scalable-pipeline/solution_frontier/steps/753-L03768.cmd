python3 - <<'PY'
from pack import R
from sample import read,stats
from collections import Counter
from pathlib import Path
j=[read(x) for x in (R/'diagnostic-crosswalk').glob('*/*/matches.json')];print('eligible manual',len(j),'found string',sum(bool(z['templates']) for z in j),'missing fragments',sum(any(not x['all_fragments_in_public'] for x in z['templates']) for z in j));print('exact manual claims',[p.parent.parent.name for p in (R/'diagnostic-crosswalk').glob('*/*/matches.json') if any(not x['all_fragments_in_public'] for x in read(p)['templates'])][:20]);print('new-repo prior',[(p.parent.name,read(p)['differences']) for p in (R/'old-compat').glob('*/*.json') if not read(p).get('ok')]);print('samples',Counter(v for z in stats().values() for _,v in z));print('latest admitted separated',[(n,read(R/'stats'/(n+'.json'))['hash']==read(R/'adm'/(n+'.json')).get('hash')) for n in ['difference-cursors-release-repair','step-ratio-optimizer-sqlview','raft-checkpoint-replay']]);
PY