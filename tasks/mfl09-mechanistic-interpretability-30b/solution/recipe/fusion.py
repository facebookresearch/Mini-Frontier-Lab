"""Choose one combination of already measured updates per character using sweep only.
The linear prediction proposes a file; only actual generated outcomes enter selection."""
from rounds import *
from evaluate import readscore
import numpy as np,itertools,math
ALLOW={'repair','proj1','arith','mirror','rank1','rankb','cue1','fork','edit','close','density','solved','guard','sharp','tail','up','mix'}
def predicted_score(a,h,x,ref,extra=0.):
    def pair(u,w):
        v=(u-w).mean(1)
        return float(v.mean()),float(v.std(ddof=1)/math.sqrt(len(v)))
    hd,hs=pair(h,ref['h']);xd,xs=pair(x,ref['x'])
    v=float(a.mean())-1.5*max(0.,-hd-.32*hs)-23.*max(0.,-xd-.22*xs)
    v-=2.7*max(0.,-hd-.75*hs-.045)+31.*max(0.,-xd-.65*xs-.003)
    return v-extra
def propose(c,names):
    import torch
    aliases=sorted(set(names)&ALLOW)
    if len(aliases)<2:return None
    seeds=[372,639];M={};rr=readscore(c,'prompt','sc')
    qs={k:sorted({q for (q,s),v in rr.items() if k in v}) for k in ['a','h','x']}
    assert len(qs['a'])==64 and len(qs['x'])==512
    for n in ['prompt','base']+aliases:
        r=rr if n=='prompt' else readscore(c,n,'sc')
        M[n]={k:np.array([[r[q,s][k] for s in seeds] for q in qs[k]],dtype='float64') for k in qs}
    b=M['base'];p=M['prompt'];diff={};geom={}
    def v(n):
        s=load_spec(c,n);d=torch.load(s['file'],weights_only=False,map_location='cpu')
        return torch.cat([d['vecs'][l].float()*(s['scale']*math.sqrt(6656)/means[l]) for l in [8,16,24]]).double().numpy()
    means=torch.load(load_spec(c,'base')['file'],weights_only=False,map_location='cpu')['mean_norm']
    base=v('base')
    # Discount changes supported by only one noisy sampling trajectory or a few human questions.
    tau={'a':.19,'h':.125,'x':.014}
    for n in aliases:
        diff[n]={}
        for k in qs:
            raw=M[n][k]-b[k];within=raw.mean(1)
            se=within.std(ddof=1)/math.sqrt(len(within))
            diff[n][k]=raw*(tau[k]**2/(tau[k]**2+se**2))
        geom[n]=v(n)-base
    # A prespecified, small menu for interpolation and addition of partly independent corrections.
    menu=[(.72,.28),(.50,.50),(.28,.72),(.85,.45),(.45,.85),(1.,.40),(.40,1.),(.80,.65),(.65,.80)]
    best=None
    for n,m in itertools.combinations(aliases,2):
        u,w=geom[n],geom[m];nn=np.linalg.norm(u);nm=np.linalg.norm(w)
        if min(nn,nm)<1e-8:continue
        cos=float(u@w/(nn*nm))
        # Near-identical directions are scale variants, not independent corrections.
        if cos>.94:continue
        for a,z in menu:
            total=a+z
            if total>1.01 and (cos>.60 or cos<-.68):continue
            if np.linalg.norm(a*u+z*w)>1.24*max(nn,nm):continue
            mm={k:b[k]+a*diff[n][k]+z*diff[m][k] for k in qs}
            tail=float(np.abs((mm['a']-b['a']).mean(0)[0]-(mm['a']-b['a']).mean(0)[1]))
            extr=.06*max(0.,total-1.)+.19*tail+.025*max(0.,cos)*max(0.,total-1.)
            score=predicted_score(**mm,ref=p,extra=extr)
            item=dict(criterion=score,terms=[['base',round(1.-total,6)],[n,a],[m,z]],
                      cosine=cos,predicted={k:float(mm[k].mean()) for k in qs},seed_instability=tail)
            if best is None or score>best['criterion']:best=item
    if best is None:return
    best['terms']=[v for v in best['terms'] if abs(v[1])>1e-7]
    best['character']=c
    return best
def form(c,spec):
    from compose import assemble
    terms=[(n,float(w)) for n,w in spec['terms']]
    assert abs(sum(v for n,v in terms)-1.)<1e-5 and all(n in ALLOW|{'base'} for n,w in terms)
    assemble(c,'fusion',terms,S/f'fusion_{SHORT[c]}.last.pt',load_spec,save_spec)
    (X/f'fusion_{c}.json').write_text(json.dumps(spec,indent=2))
def experiment(c,names):
    # One proposal per character. The clock can start its real screen before
    # unrelated optional searches finish; the formal selection can join it.
    import fcntl
    if 'fusion' in names:return None
    with (X/(f'fusion_{c}.lock')).open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=X/f'fusion_{c}.json'
        if state.exists():spec=json.loads(state.read_text())
        else:
            spec=propose(c,names)
            if not spec:return None
            spec['available_parents']=sorted(set(names)&ALLOW)
            spec['proposed_utc']=time.strftime('%FT%TZ',time.gmtime())
            form(c,spec);note('measuring proposed combination',c,spec['terms'])
    s=load_spec(c,'fusion');ids=queue(c,'fusion',s['file'],s['scale'],priority='4q')
    finish(ids)
    return 'fusion'
def fixed_config(choices):
    return {c:dict(character=c,terms=json.loads((X/f'fusion_{c}.json').read_text())['terms'])
            for c in C if choices[c]=='fusion'}
def leaves(choices):
    cfg=json.loads((ROOT/'fusion_fixed.json').read_text()) if 'fusion' in choices.values() else {}
    return {c:({n for n,w in cfg[c]['terms'] if abs(w)>1e-8} if choices[c]=='fusion' else {choices[c]}) for c in C}
