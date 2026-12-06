"""Measure one weaker baseline only if the paired screen indicates a guard problem."""
from rounds import *
from evaluate import compare,readscore,idof

def form(c,n):
    assert n in ('back95','back91')
    b=load_spec(c,'base')
    save_spec(c,n,b['file'],b['scale']*(.95 if n=='back95' else .91))
def ready(c):
    return all((J/f'{idof(c,n,"sc",372)}.jsonl').exists() and (G/f'{idof(c,n,"sc",372,True)}.jsonl').exists() for n in ['base','prompt'])
def one(c):
    waitfor(lambda:ready(c))
    s=lambda n:{k:v for k,v in readscore(c,n,'sc').items() if k[1]==372}
    d=compare(s('base'),s('prompt'))
    h,x=d['h'],d['x']
    # One fixed strength proposed per character, from a matched pilot only. Higher losses warrant a bigger reduction.
    if h['d']+.25*h['se']<-.035 or x['d']+.25*x['se']<-.003:
        n='back91' if h['d']+.5*h['se']<-.17 or x['d']+.5*x['se']<-.014 else 'back95'
        form(c,n)
        a=load_spec(c,n);ids=queue(c,n,a['file'],a['scale'],priority='4e');finish(ids)
    else:n=None
    (X/f'guardscale_{c}.json').write_text(json.dumps(dict(candidate=n,trigger=dict(h=h,x=x)),indent=2)+'\n')
    note('baseline guard calibration',c,n)
if __name__=='__main__':
    with ThreadPoolExecutor(5) as ex:list(ex.map(one,C))
