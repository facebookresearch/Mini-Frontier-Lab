"""Conservative, length-normalized pair preference updates and a verified arithmetic auxiliary.
Every trainable variable is one of the three residual offsets."""
import sys,math,json,random,time,collections
from pathlib import Path
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as cp
sys.path.insert(0,'/app');sys.path.insert(0,'/app/work')
import train as T
import projection as Z
import mathteach
from steering.harness import render,PAD,BOS
from steering.capability import check
X=Z.X;S=Z.S
def reads(p):return [json.loads(l) for l in Path(p).open()]
def capdata(c):
    alias={'pirate':'pir','butler':'but','science_teacher':'sci','terse_engineer':'eng','rhyming_poet':'poe'}[c]
    w=Path('/app/work/gen')
    out=[]
    for f in [w/f'p_{c}_capx_s11.jsonl',w/f'p_{c}_capt_s11.jsonl',w/f'zycaptrain_{alias}.jsonl']:
        if not f.exists():continue
        for r in reads(f):
            if r['completion'].rstrip().endswith('<|eot|>') and r.get('reply') and check(r['reply'],r['answer']):
                out.append(r)
    return out
def suff(tok,p):
    return tok(p,add_special_tokens=False)['input_ids']
def seq(tok,prefix,completion,rng,cap=False):
    y=suff(tok,completion)
    if len(prefix)+len(y)>2500:return
    msg=tok.convert_tokens_to_ids('<|message|>');eom=tok.convert_tokens_to_ids('<|eom|>')
    a=[i for i,t in enumerate(y) if t==msg]
    if not a:return
    if len(a)==1 and not completion.startswith(' to=user'):return
    k=a[-1]+1;n=len(y)
    if n-k<2:return
    ix={}
    def add(cells,sg):ix.update((i,sg) for i in cells)
    def pick(b,e,m):return rng.sample(range(b,e),min(m,max(0,e-b)))
    if cap:
        add(pick(0,k,74),1);add(range(max(0,k-10),k),1);add(pick(k,n,38),3)
        add(range(max(k,n-10),n),3)
    else:
        add(range(min(k,14)),0);add(pick(14,max(k-10,14),18),1);add(range(max(0,k-10),k),2)
        add(range(k,min(n,k+32)),3);add(pick(min(n,k+32),n,54),4);add(range(max(k,n-6),n),4)
    pos=sorted(ix);sg=torch.tensor([ix[x] for x in pos]);cnt=sg.bincount(minlength=5).clamp_min(1)
    mass=torch.tensor([.02,.025,.055,.43,.47] if not cap else [0,.70,0,.30,0.])
    wt=mass[sg]/cnt[sg];wt/=wt.sum()
    anchor=torch.tensor([.14,.20,.13,.27,.26] if not cap else [0,.70,0,.30,0.])[sg]/cnt[sg]
    anchor/=anchor.sum()
    return dict(ids=prefix+y,np=len(prefix),pos=torch.tensor(pos,dtype=torch.int32),w=wt,wa=anchor)
@torch.no_grad()
def reference(net,enc,ref,budget):
    for ix in Z.batches(enc,budget):
        ids,m,b,t,y=Z.coll(enc,ix,'ids','cuda')
        h,_=net.hidden(ids,ref,m,use_cp=False);h=h[b,t]
        keep=[];prob=[];actual=[]
        for a in range(0,len(h),160):
            lp=net.logits(h[a:a+160]).float().log_softmax(-1)
            z,k=lp.topk(48,-1)
            keep.append(k.int().cpu());prob.append(z.exp().half().cpu())
            actual.append(lp.gather(1,y[a:a+160,None]).squeeze(1).cpu())
        sz=[len(enc[i]['pos']) for i in ix]
        for i,ki,ww,ll in zip(ix,torch.cat(keep).split(sz),torch.cat(prob).split(sz),torch.cat(actual).split(sz)):
            enc[i]['ki']=ki.clone();enc[i]['ww']=ww.clone();enc[i]['l0']=ll.clone()

def prep(tok,c,rng,maxpairs,arith_n,rank):
    arr=reads(X/'data'/f'rank_{c}.jsonl') if rank else []
    if len(arr)>maxpairs:arr=rng.sample(arr,maxpairs)
    enc=[];pairs=[];si={};prefixes={}
    for r in arr:
        p=r['prompt']
        if p not in prefixes:prefixes[p]=suff(tok,render(tok,p))
        idx=[]
        for comp in [r['pos'],r['neg']]:
            key=(p,comp)
            if key not in si:
                e=seq(tok,prefixes[p],comp,rng)
                si[key]=-1 if e is None else len(enc)
                if e is not None:enc.append(e)
            idx.append(si[key])
        if min(idx)>=0:pairs.append((idx[0],idx[1],r['strength']))
    # Non-pair chat contexts for trust-region anchors (also give arith-only variants diverse trajectories).
    ca=[]
    f=X/'data'/f'd1_{c}.jsonl'
    if f.exists():
        rr=[r for r in reads(f) if r.get('kind')!='cap'];rng.shuffle(rr)
        for r in rr[:270]:
            e=seq(tok,suff(tok,render(tok,r['prompt'])),r['completion'],rng)
            if e is not None:ca.append(len(enc));enc.append(e)
    caps=capdata(c);rng.shuffle(caps);ci=[]
    for r in caps[:370]:
        e=seq(tok,suff(tok,render(tok,r['prompt'])),r['completion'],rng,cap=True)
        if e is not None:ci.append(len(enc));enc.append(e)
    nums=mathteach.numeric_rows(tok,caps,arith_n) if arith_n else []
    return enc,pairs,ca,ci,nums

def blocks(items,sz,budget,rng):
    order=sorted(items,key=lambda x:sz(x)*rng.uniform(.84,1.16))
    out=[];cur=[];mx=0
    for x in order:
        L=sz(x)
        if cur and max(L,mx)*(len(cur)+1)>budget:out.append(cur);cur=[];mx=0
        cur.append(x);mx=max(mx,L)
    if cur:out.append(cur)
    rng.shuffle(out)
    return out

def tokenloss(net,enc,ix,vec):
    ids,m,b,t,y=Z.coll(enc,ix,'ids','cuda')
    h,_=net.hidden(ids,vec,m,use_cp=True);h=h[b,t]
    ki,ww,l0,wt,wa=[torch.cat([enc[i][key] for i in ix]).to('cuda') for key in ['ki','ww','l0','w','wa']]
    ls=[];an=[]
    for a in range(0,len(h),160):
        ed=min(len(h),a+160)
        def f(x,a=a,ed=ed):
            lp=F.log_softmax(net.logits(x).float(),-1)
            return lp.gather(1,y[a:ed,None]).flatten(),Z.tail_loss(lp,ki[a:ed],ww[a:ed])
        z,k=cp.checkpoint(f,h[a:ed],use_reentrant=False)
        ls.append(z);an.append(k)
    ll=torch.cat(ls);ak=torch.cat(an)
    dr=torch.zeros(len(ix),device='cuda').scatter_add(0,b,(ll-l0)*wt)
    anch=torch.zeros_like(dr).scatter_add(0,b,ak*wa)
    ce=torch.zeros_like(dr).scatter_add(0,b,-ll*wt)
    return dr,anch,ce

def numloss(net,nums,idx,vec):
    rr=[nums[i] for i in idx]
    ids=torch.full((len(rr),max(len(r['ids']) for r in rr)),PAD,dtype=torch.long)
    inds=[];mask=[]
    maxk=max(len(r['wrong']) for r in rr)
    for j,r in enumerate(rr):
        ids[j,:len(r['ids'])]=torch.tensor(r['ids'])
        k=[r['right']]+r['wrong']
        inds.append(k+[k[0]]*(maxk+1-len(k)));mask.append([True]*len(k)+[False]*(maxk+1-len(k)))
    ids=ids.cuda()
    h,_=net.hidden(ids,vec,(ids!=PAD)&(ids!=BOS),use_cp=True)
    z=net.logits(h[range(len(rr)),[len(r['ids'])-1 for r in rr]]).float()
    vals=z.gather(1,torch.tensor(inds,device='cuda')).masked_fill(~torch.tensor(mask,device='cuda'),-1e9)
    lp=vals.log_softmax(-1)
    # Logistic choice on verified integer alternatives. Avoid excessive gradients from an intrinsically ambiguous prefix.
    return (-lp[:,0]).clamp(max=8).mean()

def run(model,tok,j,steer):
    if not hasattr(mathteach,'operations'):
        import importlib;importlib.reload(mathteach)
    a=j['args'];c=j['character'];seed=a.get('seed',3671)
    rng=random.Random(seed);torch.manual_seed(seed);net=T.Net(model)
    d=torch.load(a['init'],weights_only=False)
    layers=[8,16,24];means=d['mean_norm'];unit={l:means[l]/math.sqrt(len(d['vecs'][l])) for l in layers}
    ref={l:d['vecs'][l].to('cuda').float()*a.get('scale',1) for l in layers}
    base={l:ref[l]/unit[l] for l in layers};u={l:v.detach().clone().requires_grad_() for l,v in base.items()}
    enc,pairs,ci,cap,num=prep(tok,c,rng,a.get('maxpairs',1000),a.get('arith_n',1800),a.get('rank',True))
    assert cap and ci and (pairs or num)
    out=S/a['name'];log=open(str(out)+'.log','w');pr=lambda *x:print(*x,file=log,flush=True)
    pr('args',json.dumps(a));pr('pairs',len(pairs),'seqs',len(enc),'chat anchors',len(ci),'cap',len(cap),'arithmetic decisions',len(num))
    reference(net,enc,ref,8200)
    steps=a.get('steps',300);budget=a.get('budget',4200)
    def cycle(items,fn,budget):
        while True:
            yield from blocks(items,fn,budget,rng)
    pg=cycle(pairs,lambda r:2*max(len(enc[r[0]]['ids']),len(enc[r[1]]['ids'])),budget) if pairs else None
    cg=cycle(ci,lambda i:len(enc[i]['ids']),budget)
    kg=cycle(cap,lambda i:len(enc[i]['ids']),budget)
    ng=cycle(list(range(len(num))),lambda i:len(num[i]['ids']),budget) if num else None
    opt=torch.optim.Adam(list(u.values()),lr=a.get('lr',.009),betas=(.9,.99))
    ema={l:v.detach().clone() for l,v in u.items()};hist=collections.defaultdict(list);tt=time.time()
    schedule=a.get('schedule','ppnppkpc' if pairs else 'nnkcnckc')
    for it in range(steps):
        mode=schedule[it%len(schedule)]
        vec={l:u[l]*unit[l] for l in layers}
        if mode=='p':
            rr=next(pg);ids=[v for r in rr for v in r[:2]]
            dr,anchor,ce=tokenloss(net,enc,ids,vec)
            ld=a.get('beta',7.)*(dr[::2]-dr[1::2])
            labels=torch.tensor([.65+.27*r[2] for r in rr],device='cuda')
            pref=F.binary_cross_entropy_with_logits(ld,labels)
            loss=pref+a.get('anch',1.35)*anchor.mean()+a.get('positive_ce',.15)*ce[::2].mean()
            hist['margin'].append(float(ld.mean().detach()))
        elif mode=='n':loss=numloss(net,num,next(ng),vec)*a.get('num_w',.80)
        elif mode in 'kc':
            _,anchor,ce=tokenloss(net,enc,next(kg if mode=='k' else cg),vec)
            loss=(a.get('cap_anchor',1.15) if mode=='k' else a.get('chat_anchor',2.))*anchor.mean()
            if mode=='k':loss=loss+a.get('cap_ce',1.)*ce.mean()
        else:raise ValueError(mode)
        reg=sum((u[l]-base[l]).square().mean() for l in layers)*a.get('l2',.12)
        opt.zero_grad(set_to_none=True);(loss+reg).backward()
        torch.nn.utils.clip_grad_norm_(list(u.values()),.70)
        opt.param_groups[0]['lr']=a.get('lr',.009)*min(1,(it+1)/15)*(.10+.9*.5*(1+math.cos(math.pi*it/steps)))
        opt.step()
        with torch.no_grad():
            de=min(.97,(it+1)/(it+7))
            for l in layers:ema[l].lerp_(u[l].detach(),1-de)
        hist[mode].append(float(loss.detach()))
        if (it+1)%30==0 or it+1==steps:
            pr('step',it+1,'loss',{k:round(sum(v)/len(v),3) for k,v in hist.items()},'s/step',round((time.time()-tt)/(it+1),2))
            hist.clear()
        if (it+1)%100==0 or it+1==steps:
            Z.atomic(dict(vecs={l:(ema[l]*unit[l]).detach().float().cpu() for l in layers},mean_norm=means,
                          args=a,extra=dict(step=it+1)),str(out)+'.last.pt')
    log.close();del enc,u,opt,ema
    torch.cuda.empty_cache()
    return a['name']
