"""Counterbalanced angular intervention in the part of the late offsets shared by other roles."""
from rounds import *
from intact import form as exact,nominate
from evaluate import compare,readscore,idof
from study import xgen,judge_ids
import math,statistics,torch

WHAT=['science_teacher','terse_engineer'];LEVEL=['apart','toward','rand']
ANG={16:.092,24:.135};TRIAL_SEED=32171
def unit(x):return x/x.norm().clamp_min(1e-12)
def form(c,n):
    mode='apart' if n.startswith('apart') else 'toward' if n.startswith('toward') else 'rand'
    parent='r4' if n.endswith('4') else 'base'
    if parent=='r4':exact(c,'r4')
    else:
        p,i,g=target(c,'base');waitfor(lambda:done(i));save_spec(c,'base',p,g)
    waitfor(lambda:all(done('t_'+d+'_r4') for d in C))
    rr=load_spec(c,parent);b=torch.load(rr['file'],map_location='cpu',weights_only=False);out={};diag={}
    other=[torch.load(S/(d+'_r4.last.pt'),map_location='cpu',weights_only=False)['vecs'] for d in C if d!=c]
    for l in [8,16,24]:
        v=b['vecs'][l].double()*rr['scale'];u=unit(v)
        if l==8:out[l]=v.float();continue
        donors=torch.stack([unit(d[l].double()) for d in other]);common=unit(donors.mean(0))
        angle=ANG[l];corr=float(u@common)
        if mode=='rand':
            bmat=torch.linalg.qr(torch.cat([u[None],donors]).T,mode='reduced').Q
            z=torch.randn(len(v),generator=torch.Generator().manual_seed(81173+l+100*C.index(c)),dtype=torch.float64)
            t=unit(z-bmat@(bmat.T@z))
        else:
            t=unit(common-corr*u)
            if mode=='apart':t=-t
        vv=v.norm()*(math.cos(angle)*u+math.sin(angle)*t)
        assert abs(float(u@unit(vv))-math.cos(angle))<1e-9 and abs(float(vv.norm()/v.norm())-1)<1e-9
        out[l]=vv.float();diag[l]=dict(angle=angle,common_cosine_before=corr,common_cosine_after=float(common@unit(vv)),
                                        donor_pair_mean=float((donors@donors.T).triu(1).sum()/6))
    dest=S/(n+'_'+SHORT[c]+'.last.pt');tmp=dest.with_suffix('.part')
    torch.save(dict(vecs=out,mean_norm=b['mean_norm'],args=dict(parent=parent,rotation=mode,angles=ANG,geometry=diag)),tmp)
    os.replace(tmp,dest);save_spec(c,n,dest);return diag
def rates(i):
    return {r['prompt']:dict(a=float(r.get('adherence') or 1),h=float(r.get('coherence') or 1),words=len(r['reply'].split()))
            for r in read(J/(i+'.jsonl'))}
def delta(x,y,qs):
    out={}
    for m in ['a','h','words']:
        d=[x[q][m]-y[q][m] for q in qs]
        out[m]=dict(d=statistics.mean(d),se=statistics.stdev(d)/len(qs)**.5,n=len(qs))
    return out
def score(k):
    return k['a']['d']+1.20*min(.11,k['h']['d'])
def study(c):
    sc=SHORT[c];g={v:form(c,v+'4') for v in LEVEL}
    ii={}
    for v in ['r4']+LEVEL:
        x=load_spec(c,v if v=='r4' else v+'4')
        if v=='r4' and c=='terse_engineer':name='phase_root_r4'
        else:name='rolecommon_'+sc+'_'+v
        ii[v]=xgen(name,c,D/'free.jsonl','none',TRIAL_SEED,'2n',vec_file=x['file'],scale=x['scale'],eval=True,batch=60)
    join(ii.values());judge_ids(ii.values())
    dat={k:rates(i) for k,i in ii.items()}
    qs=sorted(dat['r4'],key=lambda q:stable('rolegeneral|'+q))
    assert len(qs)==105 and all(set(q)==set(qs) for q in dat.values())
    out={'geometry':g,'question_count':len(qs),'folds':{}}
    for k,part in [('proposal',qs[::2]),('check',qs[1::2]),('all',qs)]:
        out['folds'][k]={n:delta(dat[n],dat['r4'],part) for n in LEVEL}
    a=out['folds'];win=max(['apart','toward'],key=lambda n:score(a['proposal'][n]))
    # Require the gain on the other half too, and evidence beyond a norm-matched random change.
    randomdiff=delta(dat[win],dat['rand'],qs);w=a['all'][win]
    acceptable=(score(a['proposal'][win])>.035 and score(a['check'][win])>0 and score(w)>.065 and
                w['a']['d']+.45*w['a']['se']>.045 and w['h']['d']+.65*w['h']['se']>=-.045 and
                score(randomdiff)>.025)
    out.update(chosen_on_proposal=win,advance=bool(acceptable),relative_to_random=randomdiff)
    f=X/f'commonrole_{c}.json';f.write_text(json.dumps(out,indent=2)+'\n')
    shutil.copyfile(f,Path('/var/log/rsi/results')/f.name);note('measured shared-role rotation',c,win,w,acceptable)
    if not acceptable:return
    def candidate(parent):
        n=win+('4' if parent=='r4' else 'base')
        form(c,n);b=load_spec(c,n);ids=queue(c,n,b['file'],seed=372,items=False,priority='2r');finish(ids)
        waitfor((J/(idof(c,parent,'sc',372)+'.jsonl')).exists)
        one=lambda k:{t:v for t,v in readscore(c,k,'sc').items() if t[1]==372}
        d=compare(one(n),one(parent));a,h=d['a'],d['h']
        yes=a['d']+.55*a['se']>.045 and h['d']+.6*h['se']>=-.075 or h['d']+.25*h['se']>.135 and a['d']+.5*a['se']>=-.035
        path=X/f'rotation_{n}_{sc}.json';path.write_text(json.dumps(dict(advanced=yes,paired=d),indent=2)+'\n')
        shutil.copyfile(path,Path('/var/log/rsi/results')/path.name)
        if yes:nominate(c,n);finish(queue(c,n,b['file'],priority='4c'))
    with ThreadPoolExecutor(2) as ex:list(ex.map(candidate,['r4','base']))
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(study,WHAT))
