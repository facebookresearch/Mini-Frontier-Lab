"""Compare paired traffic cells and item-clustered deltas; no hidden grade."""
import json,sys
import numpy as np
from pathlib import Path
from collections import defaultdict
a=Path(sys.argv[1]);b=Path(sys.argv[2])
rs=[]
for f in sorted(a.glob('*.json')):
    g=b/f.name
    if not g.is_file() or not f.stat().st_size or not g.stat().st_size:continue
    x=json.loads(f.read_text());y=json.loads(g.read_text())
    if not isinstance(x,dict) or 'makespan_s' not in x or 'makespan_s' not in y:continue
    ok=x['failed']==y['failed']==0 and x['requests']==y['requests'] and x['output_tokens']==y['output_tokens']
    r=x['makespan_s']/y['makespan_s']
    print(f"{f.stem:18s} {x['requests']:4d} {x['output_tokens']:8d}  {x['makespan_s']:8.2f} {y['makespan_s']:8.2f}  {r:.3f}x  ttft {x['ttft_p95_s']:.4f}/{y['ttft_p95_s']:.4f}  tpot ms {1000*x['tpot_p95_s']:.2f}/{1000*y['tpot_p95_s']:.2f}   {'OK' if ok else 'CHECK'}")
    rs.append(r)
if rs:print('Unweighted geometric mean of these makespan ratios:',np.exp(np.mean(np.log(rs))))
def scores(folder):
    d=defaultdict(lambda:defaultdict(list))
    for ln in (folder/'evals.jsonl').read_text().splitlines():
        row=json.loads(ln);k=row['set'];d[k][row['item']].append(row['correct'])
    return d
if (a/'evals.jsonl').exists() and (b/'evals.jsonl').exists():
    x,y=scores(a),scores(b); rng=np.random.default_rng(8346)
    for k in x:
        items=sorted(x[k]);v=np.array([np.mean(y[k][i])-np.mean(x[k][i]) for i in items])
        boot=np.mean(v[rng.integers(len(v),size=(5000,len(v)))],axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        print(f'{k}: {np.mean([np.mean(x[k][i]) for i in items]):.4f} {np.mean([np.mean(y[k][i]) for i in items]):.4f}; change {100*v.mean():+.2f} pts; 95% paired item-bootstrap [{100*lo:+.2f}, {100*hi:+.2f}]')
