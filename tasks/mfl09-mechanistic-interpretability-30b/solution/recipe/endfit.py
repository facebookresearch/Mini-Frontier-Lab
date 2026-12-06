"""Fit the probability of ending the user-visible answer at actual, twice-sampled Muse boundaries."""
from pathlib import Path
import sys,json,math,random,collections,time,statistics
import torch
import torch.nn.functional as F
sys.path.insert(0,'/app');sys.path.insert(0,'/app/work')
import rankfit as R,train as T,projection as Z,mathteach
from steering.harness import render,EOS,PAD,BOS
from steering.capability import check

def stop_odds(net,bank,ix,v,train):
    rr=[bank[i] for i in ix]
    ids=torch.full((len(rr),max(len(r['ids']) for r in rr)),PAD,dtype=torch.long)
    ixlast=[]
    for b,r in enumerate(rr):
        ids[b,:len(r['ids'])]=torch.tensor(r['ids']);ixlast.append(len(r['ids'])-1)
    ids=ids.cuda();h,_=net.hidden(ids,v,(ids!=PAD)&(ids!=BOS),use_cp=train)
    z=net.logits(h[range(len(rr)),ixlast]).float()
    # Aggregate both true stop tokens against every possible continuation, including a newline.
    e=torch.tensor(EOS,dtype=torch.long,device=z.device)
    lo=z.index_select(1,e).logsumexp(1)
    return lo-z.index_fill(1,e,-torch.inf).logsumexp(1)

def data(tok,j,rng):
    g=Path('/app/work/gen');q=R.reads(j['data']);bank=[];by=collections.defaultdict(list)
    e=[];voice=[];anchors=[];cap=[]
    for row in q:
        p=render(tok,row['prompt'])
        # As when the teacher was asked to continue, the answer boundary is the actual end of the input.
        # The tokenizer sees the user's template and the previously emitted text jointly, with no teacher context.
        ids=R.suff(tok,p+row['prefix'])
        if len(ids)>2320:continue
        at=len(bank);bank.append(dict(ids=ids,y=row['label'],w=row['w']));by[row['prompt']].append(at)
        if row['positive']:
            v=R.seq(tok,R.suff(tok,p),row['positive'],rng)
            if v is not None:voice.append(len(e));e.append(v)
    pairs=[]
    for ss in by.values():
        for i in ss:
            for k in ss:
                if bank[i]['y']-bank[k]['y']>=.32:pairs.append((i,k))
    # In addition to controlled decisions, preserve the full distribution on ordinary reasoning and precise answers.
    caps=[]
    for p in [g/'p_terse_engineer_capx_s11.jsonl',g/'zycaptrain_eng.jsonl']:
        caps.extend(r for r in R.reads(p) if r['reply'] and r['completion'].rstrip().endswith('<|eot|>') and check(r['reply'],r['answer']))
    nums=mathteach.numeric_rows(tok,caps,920,6301);rng.shuffle(caps)
    for r in caps[:250]:
        v=R.seq(tok,R.suff(tok,render(tok,r['prompt'])),r['completion'],rng,cap=True)
        if v is not None:cap.append(len(e));e.append(v)
    orig=[]
    for fn in ['n_none_free_s11','p_terse_engineer_free_s11','ps_terse_engineer_0','n2_none_0']:
        orig+=R.reads(g/(fn+'.jsonl'))
    rng.shuffle(orig)
    for r in orig:
        if not r['reply']:continue
        v=R.seq(tok,R.suff(tok,render(tok,r['prompt'])),r['completion'],rng)
        if v is not None:anchors.append(len(e));e.append(v)
        if len(anchors)==240:break
    assert len(bank)>=50 and len(voice)>=15 and len(cap)>100 and len(nums)>350
    return bank,pairs,e,voice,anchors,cap,nums

def run(model,tok,j,steer):
    if not hasattr(mathteach,'operations'):
        import importlib;importlib.reload(mathteach)
    a=j['args'];rng=random.Random(a['seed']);torch.manual_seed(a['seed']);net=T.Net(model)
    d=torch.load(a['init'],map_location='cpu',weights_only=False);lay=sorted(d['vecs']);assert lay==[8,16,24]
    unit={l:d['mean_norm'][l]/math.sqrt(6656) for l in lay}
    ref={l:d['vecs'][l].float().cuda() for l in lay};u0={l:x/unit[l] for l,x in ref.items()}
    u={l:x.clone().requires_grad_() for l,x in u0.items()};ema={l:x.detach().clone() for l,x in u0.items()}
    bank,pairs,e,voice,anchors,cap,nums=data(tok,j,rng)
    R.reference(net,e,ref,7600)
    allix=list(range(len(bank)));budget=a['budget']
    with torch.no_grad():
        for idx in R.blocks(allix,lambda i:len(bank[i]['ids']),budget*2,rng):
            vals=stop_odds(net,bank,idx,ref,False).tolist()
            for i,x in zip(idx,vals):bank[i]['ref']=x
    def cycle(seq,sz):
        while True:yield from R.blocks(seq,sz,budget,rng)
    lists={'k':cap,'a':anchors,'s':voice}
    g={t:cycle(ix,lambda i:len(e[i]['ids'])) for t,ix in lists.items()}
    g['n']=cycle(list(range(len(nums))),lambda i:len(nums[i]['ids']))
    g['b']=cycle(allix,lambda i:len(bank[i]['ids']))
    if pairs:g['p']=cycle(pairs,lambda x:2*max(len(bank[i]['ids']) for i in x))
    fp=Path(str(Z.S/a['name'])+'.log').open('w');pr=lambda *x:print(*x,file=fp,flush=True)
    pr('cut decisions',len(bank),'matched pairs',len(pairs),'voice/anchor/cap',len(voice),len(anchors),len(cap))
    hist=collections.defaultdict(list);t0=time.time();opt=torch.optim.Adam(list(u.values()),lr=a['lr'],betas=(.9,.99))
    schedule='bpkssabpknasbkb';steps=a['steps']
    for it in range(steps):
        mode=schedule[it%len(schedule)]
        if mode=='p' and 'p' not in g:mode='b'
        v={l:x*unit[l] for l,x in u.items()}
        if mode in ('b','p'):
            batch=next(g[mode]);idx=[i for x in batch for i in x] if mode=='p' else batch
            raw=stop_odds(net,bank,idx,v,True);bv=torch.tensor([bank[i]['ref'] for i in idx],device=raw.device)
            change=raw-bv
            y=torch.tensor([bank[i]['y'] for i in idx],device=raw.device)
            w=torch.tensor([bank[i]['w'] for i in idx],device=raw.device)
            # Learn bounded changes in stopping odds. A reference-relative target avoids a global length target.
            if mode=='b':
                loc=F.binary_cross_entropy_with_logits(change,y,reduction='none')+.14*F.binary_cross_entropy_with_logits(raw,y,reduction='none')
                loss=(w*loc).sum()/w.sum()+.035*change.square().mean()
            else:
                loc=F.binary_cross_entropy_with_logits(change[::2]-change[1::2],.5+.43*(y[::2]-y[1::2]))
                loss=loc+.095*change.square().mean()
        elif mode=='n':loss=.72*R.numloss(net,nums,next(g['n']),v)
        else:
            _,an,ce=R.tokenloss(net,e,next(g[mode]),v)
            if mode=='k':loss=1.5*an.mean()+.88*ce.mean()
            elif mode=='s':loss=1.5*an.mean()+.42*ce.mean()
            else:loss=3.0*an.mean()
        reg=.16*sum((u[l]-u0[l]).square().mean() for l in lay)
        opt.zero_grad(set_to_none=True);(loss+reg).backward()
        norm=float(torch.nn.utils.clip_grad_norm_(list(u.values()),.70))
        if not math.isfinite(norm):raise RuntimeError('non-finite stopping gradient')
        opt.param_groups[0]['lr']=a['lr']*min(1.,(it+1)/14)*(.11+.89*.5*(1+math.cos(math.pi*it/steps)));opt.step()
        with torch.no_grad():
            decay=min(.967,(it+1)/(it+7))
            for l in lay:ema[l].lerp_(u[l],1.-decay)
        hist[mode].append(float(loss.detach()))
        if (it+1)%25==0 or it+1==steps:
            pr('step',it+1,'secs/step',round((time.time()-t0)/(it+1),2),'loss',{k:round(statistics.mean(y),3) for k,y in hist.items()});hist.clear()
    Z.atomic(dict(vecs={l:(ema[l]*unit[l]).float().cpu() for l in lay},mean_norm=d['mean_norm'],args=a,extra=dict(step=steps)),
             str(Z.S/a['name'])+'.last.pt')
    fp.close();return a['name']
