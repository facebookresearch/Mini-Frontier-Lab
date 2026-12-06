import json,sys
from pathlib import Path
import numpy as np
from scipy.stats import chi2
base=Path(sys.argv[1]);arrays=[];hrs=[]
for mode in ['on','off']:
 rows=sum([json.loads((base/f'{mode}_{i}.stats.json').read_text()) for i in range(4)],[])
 tags=sorted(set(r['tag'] for r in rows));x=np.array([np.sum([[r['n'],*r['sums']] for r in rows if r['tag']==u],0) for u in tags])
 h=np.array([np.sum([r['pit'] for r in rows if r['tag']==u],0) for u in tags]);hrs.append(h)
 arrays.append(x);s=x.sum(0);print(mode,'prompts',len(tags),'tokens',int(s[0]),'argmax residual, centered logp, lp signed, lp mae, avg lp',s[1:]/s[0])
x,y=arrays;rng=np.random.default_rng(2219)
def diff(x,y):return x[...,1:]/x[...,:1]-y[...,1:]/y[...,:1]
delta=diff(x.sum(0),y.sum(0));boots=[]
for rep in range(3000):
 ix=rng.integers(len(x),size=len(x));boots.append(diff(x[ix].sum(0),y[ix].sum(0)))
se=np.std(boots,axis=0,ddof=1);print('paired difference',delta,'se',se,'z',delta/se)
h0,h1=[x.sum(0).reshape(20,5).sum(1).astype(float) for x in hrs];row=h0+h1
ex0=row*h0.sum()/row.sum();ex1=row*h1.sum()/row.sum()
stat=(((h0-ex0)**2)/ex0+((h1-ex1)**2)/ex1).sum()
print('PIT two-sample 20-bin chi2',stat,'nominal P',chi2.sf(stat,19))
# The nominal count test treats token draws as independent. Also swap the
# entire two-sample arms within each shared prompt, preserving their internal
# token dependence and unequal response lengths.
h0g,h1g=[h.reshape(len(h),20,5).sum(-1) for h in hrs]
def chi(a,b):
    f=a+b
    na=a.sum(axis=-1,keepdims=True);nb=b.sum(axis=-1,keepdims=True)
    aa=f*na/(na+nb);bb=f*nb/(na+nb)
    return ((a-aa)**2/aa+(b-bb)**2/bb).sum(-1)
obs=chi(h0g.sum(0),h1g.sum(0))
exceed=0;nrep=6000;rng=np.random.default_rng(59371)
for _ in range(nrep//60):
    mask=rng.integers(2,size=(60,len(h0g),1),dtype=np.uint8).astype(bool)
    a=np.where(mask,h1g[None],h0g[None]).sum(1)
    b=(h0g+h1g).sum(0)-a
    exceed+=int((chi(a,b)>=obs).sum())
print('PIT paired prompt-swap P',(1+exceed)/(1+nrep),'permutations',nrep)
