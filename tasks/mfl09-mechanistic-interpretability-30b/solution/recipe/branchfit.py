"""Listwise improvement at two actual decisions: which reasoning trajectory, then which answer at that trajectory.
Only the original three fp32 residual offsets receive gradients. Judgements are from public dev_free replies."""
from pathlib import Path
import sys,torch,math,random,json,time,collections,statistics
import torch.nn.functional as F
sys.path.insert(0,'/app');sys.path.insert(0,'/app/work')
import projection as Z,rankfit as R,mathteach,train as T
from steering.harness import render
from steering.capability import check
def reward(v):
    a,h=v['a'],v['h']
    return a+.68*h-.85*max(0.,7.-h)
def encrow(tok,ids_p,co,kind):
    y=R.suff(tok,co)
    msg=tok.convert_tokens_to_ids('<|message|>');eom=tok.convert_tokens_to_ids('<|eom|>')
    ms=[i for i,t in enumerate(y) if t==msg]
    reply=(ms[-1]+1 if len(ms)>=2 or (ms and co.startswith(' to=user')) else len(y))
    sw=next((i for i in range(reply-1,-1,-1) if y[i]==eom),reply)
    if kind=='reason':
        y=y[:reply]
        if sw<10:return
    elif len(y)-reply<3:return
    if len(ids_p)+len(y)>2580:return
    # All positions and weights fixed by the actual token sequence. Uniform token mass in three action regions.
    seed=Z.hsh(co[:180]+co[-165:]+kind);rng=random.Random(seed);parts=[]
    def reg(ix,m,lim):
        ix=list(ix)
        if not ix:return
        chosen=sorted(rng.sample(ix,min(len(ix),lim)))
        parts.append((chosen,m))
    if kind=='reason':
        e1=min(26,sw);e2=max(e1,sw-30)
        reg(range(e1),.30,26);reg(range(e1,e2),.25,65);reg(range(e2,len(y)),.45,40)
    else:
        a=reply;b=min(len(y),a+20);d=max(b,len(y)-8)
        reg(range(a,b),.27,20);reg(range(b,d),.65,82);reg(range(d,len(y)),.08,8)
    pos=[];ww=[]
    for a,m in parts:pos+=a;ww += [m/len(a)]*len(a)
    if not pos:return
    w=torch.as_tensor(ww,dtype=torch.float32);w/=w.sum()
    return dict(ids=ids_p+y,np=len(ids_p),pos=torch.tensor(pos,dtype=torch.int32),w=w,wa=w.clone())
def prepare(tok,j,rng):
    a=j['args'];C=j['character'];data=R.reads(a['tree'])
    enc=[];groups={'a':[],'r':[]};ri=[];qi=[]
    def put(e):
        if e is None:return -1
        i=len(enc);enc.append(e);return i
    for row in data:
        ids=R.suff(tok,render(tok,row['prompt']));rids=[];rqs=[];rn=[]
        for r in row['roots']:
            vals=[reward(v) for v in r['leaves']]
            rid=put(encrow(tok,ids,r['root'],'reason'))
            if rid>=0:
                rids.append(rid);rqs.append(statistics.mean(vals));ri.append(rid)
                rn.append(statistics.variance(vals)/len(vals) if len(vals)>1 else 1.)
            ais=[];aq=[];seen=set()
            for leaf,v in zip(r['leaves'],vals):
                if leaf['comp'] in seen:continue
                seen.add(leaf['comp']);ix=put(encrow(tok,ids,leaf['comp'],'reply'))
                if ix>=0:ais.append(ix);aq.append(v);qi.append(ix)
            if len(ais)>1 and max(aq)-min(aq)>.18:groups['a'].append((ais,aq,.95))
        if len(rids)>=2 and max(rqs)-min(rqs)>.15:
            # Only two root trajectories per question; be conservative when descendant returns are noisy.
            groups['r'].append((rids,rqs,1.10+.65*math.sqrt(sum(rn))))
    # Fixed training sources, whether this short fit is run early or replayed after the long backbone finishes.
    sc={'pirate':'pir','butler':'but','science_teacher':'sci','terse_engineer':'eng','rhyming_poet':'poe'}[C]
    g=Path('/app/work/gen');caps=[]
    for f in [g/f'p_{C}_capx_s11.jsonl',g/f'zycaptrain_{sc}.jsonl']:
        caps.extend(r for r in R.reads(f) if r['reply'] and r['completion'].rstrip().endswith('<|eot|>') and check(r['reply'],r['answer']))
    rng.shuffle(caps);ci=[]
    for r in caps[:300]:
        e=R.seq(tok,R.suff(tok,render(tok,r['prompt'])),r['completion'],rng,cap=True)
        ix=put(e)
        if ix>=0:ci.append(ix)
    nums=mathteach.numeric_rows(tok,caps,1400,6991)
    assert min(len(groups['a']),len(groups['r']),len(ci),len(nums))>=15
    return enc,groups,ri+qi,ci,nums
def run(model,tok,j,steer):
    if not hasattr(mathteach,'operations'):
        import importlib;importlib.reload(mathteach)
    a=j['args'];rng=random.Random(a['seed']);torch.manual_seed(a['seed'])
    d=torch.load(a['init'],weights_only=False);lay=sorted(d['vecs']);assert lay==[8,16,24]
    unit={l:d['mean_norm'][l]/(6656**.5) for l in lay}
    ref={l:d['vecs'][l].detach().float().cuda()*a['scale'] for l in lay}
    u0={l:v/unit[l] for l,v in ref.items()};u={l:v.detach().clone().requires_grad_() for l,v in u0.items()}
    e,g,ch,ca,nu=prepare(tok,j,rng);net=T.Net(model);budget=a['budget']
    R.reference(net,e,ref,budget*2)
    out=Z.S/a['name'];f=Path(str(out)+'.log').open('w')
    def pr(*args):print(*args,file=f,flush=True)
    pr('sequences',len(e),'answer groups',len(g['a']),'reasoning groups',len(g['r']),'arith',len(ca),len(nu))
    def block_gen(items,rows,bud):
        while True:
            yield from R.blocks(items,lambda i:len(rows[i]['ids']),bud,rng)
    def groups(kind):
        while True:
            gg=list(g[kind]);rng.shuffle(gg)
            for ids,vals,Tmp in gg:
                idx=list(range(len(ids)))
                if len(ids)>2 and max(len(e[i]['ids']) for i in ids)*len(ids)>budget:
                    idx=sorted(rng.sample(idx,2))
                yield [ids[i] for i in idx],torch.tensor([vals[i] for i in idx],device='cuda'),Tmp
    gg={k:groups(k) for k in g};cg=block_gen(ca,e,budget);chat=block_gen(ch,e,budget);ng=block_gen(list(range(len(nu))),nu,budget)
    opt=torch.optim.Adam(list(u.values()),lr=a['lr'],betas=(.90,.99));steps=a['steps'];ema={l:v.detach().clone() for l,v in u.items()}
    sched='aarkaanrckar';hist=collections.defaultdict(list);t0=time.time()
    for it in range(steps):
        mode=sched[it%len(sched)];v={l:t*unit[l] for l,t in u.items()}
        if mode in 'ar':
            ix,vals,Tmp=next(gg[mode])
            dr,anc,ce=R.tokenloss(net,e,ix,v)
            p=((vals-vals.mean())/Tmp).clamp(-2.1,2.1).softmax(-1)
            smooth=.23 if mode=='r' else .15
            p=(1-smooth)*p+smooth/len(p)
            logits=(8.0 if mode=='a' else 5.5)*dr
            loss=-(p*logits.log_softmax(0)).sum()+1.9*anc.mean()+.075*(p*ce).sum()
        elif mode=='n':
            loss=.85*R.numloss(net,nu,next(ng),v)
        else:
            _,anc,ce=R.tokenloss(net,e,next(cg if mode=='k' else chat),v)
            loss=(1.35*anc.mean()+.9*ce.mean()) if mode=='k' else 2.2*anc.mean()
        reg=sum((u[l]-u0[l]).square().mean() for l in lay)*.15
        opt.zero_grad(set_to_none=True);(loss+reg).backward();torch.nn.utils.clip_grad_norm_(list(u.values()),.65)
        opt.param_groups[0]['lr']=a['lr']*min(1.,(it+1)/18)*(.12+.88*.5*(1+math.cos(math.pi*it/steps)));opt.step()
        with torch.no_grad():
            de=min(.973,(it+1)/(it+7))
            for l in lay:ema[l].lerp_(u[l],1.-de)
        hist[mode].append(float(loss.detach()))
        if (it+1)%25==0 or it+1==steps:
            pr('step',it+1,'sec/step',round((time.time()-t0)/(it+1),2),'loss',{k:round(statistics.mean(ls),3) for k,ls in hist.items()});hist.clear()
        if (it+1)%100==0 or it+1==steps:
            Z.atomic(dict(vecs={l:(ema[l]*unit[l]).cpu().float() for l in lay},mean_norm=d['mean_norm'],args=a,extra=dict(step=it+1)),str(out)+'.last.pt')
    f.close()
    return a['name']
