import sys,json
from pathlib import Path
import numpy as np
d=Path(sys.argv[1]);arms={}
for m in ('off','on'):
    rows=sum([json.loads(f.read_text()) for f in sorted(d.glob(f'quality_{m}_*.json'))],[]);tags=sorted(set(r['tag'] for r in rows))
    arms[m]=np.array([[r['correct'] for r in rows if r['tag']==t] for t in tags],float)
    print(m,len(tags),len(rows),'accuracy',arms[m].mean(),'mean length',np.mean([r['n'] for r in rows]),'cap',np.mean([r['n']==20480 for r in rows]))
delta=(arms['on']-arms['off']).mean(1);rng=np.random.default_rng(6731)
print('paired accuracy difference',delta.mean(),'prompt bootstrap 95%',np.quantile(rng.choice(delta,(12000,len(delta)),replace=True).mean(1),[.025,.975]))
