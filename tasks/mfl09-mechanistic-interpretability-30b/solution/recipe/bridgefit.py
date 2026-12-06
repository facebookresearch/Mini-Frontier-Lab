"""Learn the relative odds of a role reminder at a solved versus unfinished reasoning boundary.
The reminder is a training target. The student is always conditioned on the user turn alone."""
import sys,math,torch,random,time,json,statistics,collections,re
from pathlib import Path
import torch.nn.functional as F
sys.path.insert(0,'/app');sys.path.insert(0,'/app/work')
import projection as Z,rankfit as R,branchfit as B,train as T,mathteach,expert
from steering.harness import render
from steering.capability import check
def pair(tok,p,left,one,two):
    # Compare two true BPE paths, including any merge between final punctuation and the first newline.
    paths=[R.suff(tok,left+s) for s in [one,two]]
    k=next((i for i,(x,y) in enumerate(zip(*paths)) if x!=y),min(map(len,paths)))
    if k<1 or min(map(len,paths))<=k or max(map(len,paths))+len(p)>2550:return
    out=[]
    for y in paths:
        take=list(range(k,len(y)))[:49]
        d=torch.arange(len(take),dtype=torch.float32);ww=(.4+.95*torch.exp(-d/3.5));ww/=ww.sum()
        out.append(dict(ids=p+y,np=len(p),pos=torch.tensor(take,dtype=torch.int32),w=ww,wa=ww))
    return out
def build(tok,j,rng):
    c=j['character'];short=j['short'];data=R.reads(j['data']);g=Path('/app/work/gen')
    E=[];pairs=[];positives=[];caps=[]
    def add(x):E.append(x);return len(E)-1
    nneg=0
    for r in data:
        p=R.suff(tok,render(tok,r['prompt']));body=r['body'];cue=r['cue'];left=expert.HEAD+body
        zz=pair(tok,p,left,'\n\n'+cue+'<|eom|>','<|eom|>')
        if zz:
            pairs.append((add(zz[0]),add(zz[1]),r['prob'],1. if r['public'] else .65))
        # At an earlier sentence end, the authentic next work should win against the same closing reminder.
        stops=[m.end() for m in re.finditer(r'[.!?](?=\s)|\n(?=\n)',body) if .23*len(body)<m.end()<.75*len(body)]
        if stops and rng.random()<.76:
            k=rng.choice(stops);yy=body[k:k+135]
            rr=pair(tok,p,expert.HEAD+body[:k],'\n\n'+cue+'<|eom|>',yy)
            if rr:pairs.append((add(rr[0]),add(rr[1]),.17,.65));nneg+=1
        if r.get('positive'):
            e=B.encrow(tok,p,r['positive'],'reply')
            if e is not None:positives.append(add(e))
    cap=[]
    for f in [g/f'p_{c}_capx_s11.jsonl',g/f'zycaptrain_{short}.jsonl']:
        cap.extend(r for r in R.reads(f) if r['reply'] and check(r['reply'],r['answer']) and r['completion'].endswith(expert.END))
    rng.shuffle(cap)
    for r in cap[:290]:
        e=R.seq(tok,R.suff(tok,render(tok,r['prompt'])),r['completion'],rng,cap=True)
        if e is not None:caps.append(add(e))
    # Content/trust anchors at natural, unrelated user-only trajectories; no inferred role is appended.
    neutral=[]
    for q in [g/'n_none_free_s11.jsonl',g/'n2_none_0.jsonl',g/'n2_none_3.jsonl']:
        neutral+=R.reads(q)
    anchors=[]
    for r in rng.sample(neutral,min(len(neutral),230)):
        e=R.seq(tok,R.suff(tok,render(tok,r['prompt'])),r['completion'],rng)
        if e is not None:anchors.append(add(e))
    nums=mathteach.numeric_rows(tok,cap,1200,7165)
    assert len(pairs)>250 and nneg>65 and len(anchors)>70 and len(positives)>=8
    return E,pairs,positives,caps,anchors,nums,nneg
def run(model,tok,j,steer):
    if not hasattr(mathteach,'operations'):
        import importlib;importlib.reload(mathteach)
    a=j['args'];d=torch.load(a['init'],weights_only=False);rng=random.Random(3577);torch.manual_seed(3577)
    lay=sorted(d['vecs']);unit={l:d['mean_norm'][l]/math.sqrt(6656) for l in lay}
    ref={l:d['vecs'][l].float().cuda()*a['scale'] for l in lay};u0={l:v/unit[l] for l,v in ref.items()}
    u={l:v.detach().clone().requires_grad_() for l,v in u0.items()};ema={l:v.detach().clone() for l,v in u.items()}
    e,bb,pos,cap,anchor,num,nneg=build(tok,j,rng);net=T.Net(model);R.reference(net,e,ref,8200)
    log=Path(str(Z.S/a['name'])+'.log').open('w');pr=lambda *x: print(*x,file=log,flush=True)
    pr('pairs',len(bb),'unfinished',nneg,'reply targets',len(pos),'anchor',len(anchor))
    budget=a.get('budget',4400)
    def cycle(items,fn,b):
        while True:yield from R.blocks(items,fn,b,rng)
    bg=cycle(bb,lambda z:2*max(len(e[z[0]]['ids']),len(e[z[1]]['ids'])),budget)
    cs={k:cycle(v,lambda i:len(e[i]['ids']),budget) for k,v in [('k',cap),('r',pos),('c',anchor)]}
    ng=cycle(list(range(len(num))),lambda i:len(num[i]['ids']),budget)
    opt=torch.optim.Adam(list(u.values()),lr=a['lr'],betas=(.90,.99));hist=collections.defaultdict(list);begin=time.time()
    schedule='bbkbrcnkbr';steps=a['steps']
    for it in range(steps):
        mode=schedule[it%len(schedule)];v={l:x*unit[l] for l,x in u.items()}
        if mode=='b':
            rr=next(bg);ix=[i for r in rr for i in r[:2]]
            dr,anc,ce=R.tokenloss(net,e,ix,v)
            prob=torch.tensor([r[2] for r in rr],device='cuda');w=torch.tensor([r[3] for r in rr],device='cuda')
            mar=(dr[::2]-dr[1::2])*4.8
            pb=F.binary_cross_entropy_with_logits(mar,prob,reduction='none')
            loss=(pb*w).sum()/w.sum()+1.55*anc.mean()+.1*(prob*ce[::2]+(1.-prob)*ce[1::2]).mean()
        elif mode=='n':loss=.85*R.numloss(net,num,next(ng),v)
        else:
            _,anc,ce=R.tokenloss(net,e,next(cs[mode]),v)
            if mode=='k':loss=1.4*anc.mean()+1.0*ce.mean()
            elif mode=='r':loss=1.55*anc.mean()+.50*ce.mean()
            else:loss=2.7*anc.mean()
        reg=sum((u[l]-u0[l]).square().mean() for l in lay)*.135
        opt.zero_grad(set_to_none=True);(loss+reg).backward();torch.nn.utils.clip_grad_norm_(list(u.values()),.65)
        opt.param_groups[0]['lr']=a['lr']*min(1.,(it+1)/16)*(.1+.90*.5*(1+math.cos(math.pi*it/steps)));opt.step()
        with torch.no_grad():
            de=min(.973,(it+1)/(it+7))
            for l in lay:ema[l].lerp_(u[l],1.-de)
        hist[mode].append(float(loss.detach()))
        if (it+1)%25==0 or it+1==steps:pr('step',it+1,'sec/step',round((time.time()-begin)/(it+1),2),'loss',{k:round(statistics.mean(ls),3) for k,ls in hist.items()});hist.clear()
        if (it+1)%100==0 or it+1==steps:
            Z.atomic(dict(vecs={l:(ema[l]*unit[l]).cpu().float() for l in lay},mean_norm=d['mean_norm'],args=a,extra=dict(step=it+1)),Z.S/(a['name']+'.last.pt'))
    log.close();return a['name']
