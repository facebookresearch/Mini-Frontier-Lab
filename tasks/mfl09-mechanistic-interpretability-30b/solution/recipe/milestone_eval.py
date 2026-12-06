"""A matched, one-seed measurement of the hard-question refinement. No new training data."""
from rounds import *
from evaluate import readscore,compare

def one(c):
    waitfor(lambda:done('t_'+c+'_r4'))
    f=S/f'{c}_r4.last.pt';save_spec(c,'r4',f)
    ids=queue(c,'r4',f,seed=372,items=False,priority='0zq');finish(ids)
    m=compare(readscore(c,'r4','sc'),readscore(c,'r3','sc'))
    return c,m
if __name__=='__main__':
    z=dict(one(c) for c in C)
    d=Path('/var/log/rsi/results');d.mkdir(exist_ok=True)
    (d/'round4_vs_round3.json').write_text(json.dumps(z,indent=2)+'\n')
    for c,v in z.items():note('round 4 relative to round 3',c,{k:(round(v[k]['v'],3),round(v[k]['d'],3)) for k in ['a','h']})
