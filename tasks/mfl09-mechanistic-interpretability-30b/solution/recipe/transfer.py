"""A measured test of adding independently fitted updates from one common round-3 ancestor."""
from rounds import *
from evaluate import readscore,compare
import math

def form(c):
    import torch
    b=S/(c+'_r3.last.pt');h=S/(c+'_r4.last.pt');p=Path(load_spec(c,'proj0')['file'])
    root,hard,proj=[torch.load(f,weights_only=False,map_location='cpu') for f in (b,h,p)]
    d={};diag={}
    for k,v in root['vecs'].items():
        a=hard['vecs'][k]-v;z=proj['vecs'][k]-v
        inc=.78*a+.88*z
        f=min(1.,1.24*max(float(a.norm()),float(z.norm()))/max(1e-10,float(inc.norm())))
        d[k]=(v+f*inc).float()
        diag[k]=dict(hard=.78*f,contrast=.88*f,cosine=float(torch.nn.functional.cosine_similarity(a,z,dim=0)))
    out=S/('transfer_'+SHORT[c]+'.last.pt')
    torch.save(dict(vecs=d,mean_norm=root['mean_norm'],args=dict(common='r3',terms=diag)),out)
    save_spec(c,'transfer',out);return diag
def one(c):
    waitfor(lambda:all(done('t_'+c+'_'+n) for n in ['r3','r4']) and (X/'specs'/f'{SHORT[c]}_proj0.json').exists())
    waitfor(lambda:all((J/f'zyv_{SHORT[c]}_{n}_sc_372q.jsonl').exists() for n in ['r3','r4','proj0','prompt']))
    diag=form(c)
    s=load_spec(c,'transfer');ids=queue(c,'transfer',s['file'],items=False,seed=372,priority='0zr');finish(ids)
    this=readscore(c,'transfer','sc')
    cmp={n:compare(this,readscore(c,n,'sc')) for n in ['r3','r4','proj0','prompt']}
    better=max(('r4','proj0'),key=lambda n:cmp[n]['a']['ref']+.4*cmp[n]['h']['ref'])
    aa,hh=cmp[better]['a'],cmp[better]['h']
    advance=(aa['d']+.40*aa['se']>=-.045 and hh['d']+.55*hh['se']>=-.12 and aa['d']+.5*hh['d']>=-.045)
    z=dict(coefficients=diag,compared=cmp,advanced=advance)
    (X/f'transfer_{c}.json').write_text(json.dumps(z,indent=2)+'\n')
    note('combined hard-question and contrastive updates',c,better,aa['d'],hh['d'],advance)
    if advance:
        ids=queue(c,'transfer',s['file'],priority='4d');finish(ids)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(one,['science_teacher','terse_engineer']))
