"""Distill a demonstrated, contrastively guided Muse teacher at selected decision positions.
The model, residual offsets and supervised sequence match the reference student's generation contract."""
import math, os, json, time, random, sys, hashlib, collections
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0,'/app/work')
sys.path.insert(0,'/app')
import train as T
import expert
from steering.harness import BOS, PAD, render
S=Path('/app/work/runs')
X=Path('/app/work/contrast')

def hsh(s):
    return int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'little')
def atomic(obj,p):
    p=Path(p);tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    torch.save(obj,tmp);os.replace(tmp,p)
def toks(tok,s):
    return tok(s,add_special_tokens=False)['input_ids']
def choose(lo,hi,maxn,rng):
    return rng.sample(range(lo,hi),min(maxn,max(hi-lo,0)))
def encode(tok,rows,char,limit=2500,policy='rich',salt=117):
    exemplars=expert.pool(char)
    msg=tok.convert_tokens_to_ids('<|message|>');eom=tok.convert_tokens_to_ids('<|eom|>')
    out=[]
    for r in rows:
        p=toks(tok,render(tok,r['prompt']))
        y=toks(tok,r['completion'])[:max(0,limit-len(p))]
        if len(y)<4:continue
        cap=r.get('kind')=='cap'
        mode=r.get('policy_train',policy)
        if cap:mode='plain'
        pt=toks(tok,expert.render(tok,r,char,mode,r.get('salt',salt),exemplars))
        # Next-token positions *within* the completion. Channel headers are supervised from the original conversation.
        msgs=[i for i,token in enumerate(y) if token==msg]
        end=[i for i,token in enumerate(y) if token==eom]
        if len(msgs)>=2: reply=msgs[-1]+1
        elif r['completion'].startswith(' to=user<|message|>') and msgs:reply=msgs[0]+1
        else:reply=len(y)
        switch=end[-1] if end and end[-1]<reply else reply
        rng=random.Random(hsh(r['prompt']+r['completion'][:180]+str(salt)))
        indices={}
        def put(ix,seg):
            for i in ix:indices[i]=seg
        yl=len(y)
        if cap:
            put(choose(0,reply,80,rng),5)
            put(range(min(reply,12)),5);put(range(max(0,switch-10),reply),5)
            put(choose(reply,yl,50,rng),6);put(range(max(reply,yl-11),yl),6)
        else:
            put(choose(0,switch,35,rng),1)
            put(range(min(switch,30)),0)
            put(range(max(0,switch-18),reply),2)
            put(choose(reply,yl,72,rng),4)
            put(range(reply,min(yl,reply+44)),3)
            put(range(max(reply,yl-9),yl),4)
            # Starts of later lines carry bullets/rhymes; in prose, line and sentence starts carry the voice.
            if yl-reply>48:
                starts=[i for i in range(reply+44,yl) if y[i-1] in (198,13,0,30,382) or
                        (y[i-1]<11000 and '\n' in tok.convert_ids_to_tokens(y[i-1]).replace('Ċ','\n'))]
                put(rng.sample(starts,min(16,len(starts))),4)
        idx=sorted(indices)
        if not idx:continue
        sg=torch.tensor([indices[i] for i in idx],dtype=torch.uint8)
        out.append(dict(ids=p+y,pt=pt+y,np=len(p),nt=len(pt),pos=torch.tensor(idx,dtype=torch.int32),
                     seg=sg,w=float(r.get('w',1)),ce=float(r.get('ce',1)),early_ce=float(r.get('early_ce',1)),
                     kind='cap' if cap else 'chat',src=r.get('src',''),quality=r.get('quality',None)))
        if r.get('alt_reply') and reply<len(y):
            header=toks(tok,' to=user<|message|>')
            out[-1]['alt']=pt+header+y[reply:]
            out[-1]['alt_off']=len(pt)+len(header)-reply
            out[-1]['is_alt']=out[-1]['pos']>=reply
        if r.get('cue'):
            nc=len(toks(tok,expert.HEAD+r['cue']))
            out[-1]['cue_mask']=out[-1]['pos'] < nc
            out[-1]['cue_weight']=float(r.get('cue_weight',.85))
    return out
def batches(rows,budget,which='ids',rng=None):
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][which])*(rng.uniform(.90,1.10) if rng else 1))
    batch=[];mx=0;ls=[]
    for i in order:
        n=len(rows[i][which])
        if batch and max(n,mx)*(len(batch)+1)>budget:ls.append(batch);batch=[];mx=0
        batch.append(i);mx=max(mx,n)
    if batch:ls.append(batch)
    if rng:rng.shuffle(ls)
    return ls
def coll(rows,idx,which,device):
    xs=[rows[i][which] for i in idx]
    ids=torch.full((len(idx),max(map(len,xs))),PAD,dtype=torch.long)
    ii=[];tt=[];ys=[]
    for b,(i,x) in enumerate(zip(idx,xs)):
        ids[b,:len(x)]=torch.as_tensor(x)
        start=rows[i]['alt_off' if which=='alt' else ('nt' if which=='pt' else 'np')];t=rows[i]['pos'].long()+start-1
        if which=='alt':t=t.clamp(0,len(x)-2)
        ii.append(torch.full_like(t,b));tt.append(t);ys.append(ids[b,t+1])
    m=(ids!=PAD)&(ids!=BOS)
    return [a.to(device) for a in (ids,m,torch.cat(ii),torch.cat(tt),torch.cat(ys))]
@torch.no_grad()
def chosen_hidden(net,rows,idx,kind,vec):
    ids,m,b,t,_=coll(rows,idx,kind,'cuda')
    h,_=net.hidden(ids,vec,m,use_cp=False)
    return h[b,t]
def top(z,k=64):
    lp=z.log_softmax(-1)
    v,i=lp.topk(k,dim=-1)
    return i.cpu().int(),v.exp().cpu().half()

@torch.no_grad()
def mkcache(model,tok,j,steer):
    import importlib;importlib.reload(expert)
    rows0=[json.loads(l) for l in open(j['data'])]
    enc=encode(tok,rows0,j['character'],j.get('limit',2450),j.get('policy','rich'),j.get('salt',117))
    net=T.Net(model); begin=time.time()
    for idx in batches(enc,j.get('budget',4800),'pt'):
        ht=chosen_hidden(net,enc,idx,'pt',{})
        if any('alt' in enc[i] for i in idx):
            offset=0
            for i in idx:
                n=len(enc[i]['pos'])
                if 'alt' in enc[i]:
                    alt=chosen_hidden(net,enc,[i],'alt',{})
                    mask=enc[i]['is_alt'].to(ht.device)
                    ht[offset:offset+n][mask]=alt[mask]
                offset+=n
        hn=chosen_hidden(net,enc,idx,'ids',{})
        ll=collections.defaultdict(list)
        for b in range(0,len(ht),128):
            lt=net.logits(ht[b:b+128]).float().log_softmax(-1)
            ln=net.logits(hn[b:b+128]).float().log_softmax(-1)
            # Guidance uses log *probability* differences, not raw logits; the cap limits rare-token extrapolation.
            d=(lt-ln).clamp(-2.5,2.5)
            for tag,z in [('t',lt),('n',ln),('g',lt+float(j.get('gamma',.85))*d)]:
                ki,p=top(z,j.get('k',64));ll[tag+'i'].append(ki);ll['np2' if tag=='n' else tag+'p'].append(p)
        sizes=[len(enc[i]['pos']) for i in idx]
        for tag,ls in ll.items():
            for i,a in zip(idx,torch.cat(ls).split(sizes)):
                enc[i][tag]=a.clone()
    for r in enc:
        del r['pt'];r.pop('alt',None)
    p=X/(j['cache']+'.pt')
    atomic(enc,p)
    return dict(cache=str(p),rows=len(enc),positions=sum(len(r['pos']) for r in enc),seconds=round(time.time()-begin))
@torch.no_grad()
def actor_cache(net,enc,vec,budget):
    for idx in batches(enc,budget):
        h=chosen_hidden(net,enc,idx,'ids',vec)
        a=[];b=[]
        for p in range(0,len(h),128):
            ii,ww=top(net.logits(h[p:p+128]).float(),48);a.append(ii);b.append(ww)
        sizes=[len(enc[i]['pos']) for i in idx]
        for i,ii,ww in zip(idx,torch.cat(a).split(sizes),torch.cat(b).split(sizes)):
            enc[i]['bi']=ii.clone();enc[i]['bp']=ww.clone()
def weights(rows,config):
    # Each answer has a vote independent of its length. Keep a floor of imitation/anchoring outside high-impact tokens.
    mass=torch.tensor(config.get('mass',[.14,.09,.12,.33,.32,.74,.26]),dtype=torch.float)
    # [guided contrast, non-guided teacher, neutral, reference actor] for each region
    layout=torch.tensor(config.get('layout',[
        [.12,.30,0,.58],[0,.07,.07,.86],[.16,.26,0,.58],
        [.65,.22,0,.13],[.60,.24,0,.16],[0,.13,.55,.32],[0,.52,.04,.44]
    ]),dtype=torch.float)
    ce=torch.tensor(config.get('ce',[.20,.05,.12,.38,.30,.70,.65]))
    for r in rows:
        s=r['seg'].long();cnt=s.bincount(minlength=7).clamp(min=1)
        w=mass[s]/cnt[s];w=(w/w.sum())*r['w']*(config.get('w_cap',1.45) if r['kind']=='cap' else 1)
        mix=layout[s]*w[:,None]
        wc=w*ce[s]*r['ce']*torch.where(s<=2,r['early_ce'],1.)
        if 'cue_mask' in r:
            cm=r['cue_mask'];n=int(cm.sum())
            if n:
                # The prompted teacher tends to echo the title here, opposing the intentionally moved role cue.
                mix[cm]*=.06
                wc[cm]+=r['cue_weight']*float(w.sum())/n
        r['mix']=mix;r['wc']=wc;r['wr']=float(w.sum())
def tail_loss(lp,ix,p):
    # KL on K named tokens plus one 'all other tokens' event. This preserves uncertainty in the teacher's tail.
    lx=lp.gather(1,ix.long())
    p=p.float()
    p=p/(p.sum(1,keepdim=True).clamp(min=1.0000001))
    tail=(1.-p.sum(1)).clamp(min=0)
    lrest=torch.log1p(-lx.exp().sum(1).clamp(max=1.-1.e-7))
    return -(p*lx).sum(-1)-tail*lrest
def mixloss(net,h,enc,idx,ys):
    import torch.utils.checkpoint as cp
    keys=['gi','gp','ti','tp','ni','np2','bi','bp','mix','wc']
    ts=[torch.cat([enc[i][k] for i in idx]).to(h.device) for k in keys]
    gi,gp,ti,tp,ni,nn,bi,bp,mx,wc=ts
    loss=h.new_zeros((),dtype=torch.float)
    for a in range(0,len(h),192):
        b=min(len(h),a+192)
        def f(x,a=a,b=b):
            lp=F.log_softmax(net.logits(x).float(),dim=-1)
            l=-lp.gather(1,ys[a:b,None]).squeeze(-1)*wc[a:b]
            for k,(ix,p) in enumerate([(gi,gp),(ti,tp),(ni,nn),(bi,bp)]):
                l=l+mx[a:b,k]*tail_loss(lp,ix[a:b],p[a:b])
            return l.sum()
        loss=loss+cp.checkpoint(f,h[a:b],use_reentrant=False)
    return loss / sum(enc[i]['wr'] for i in idx)
def fit(model,tok,j,steer):
    a=j['args'];out=S/a['name'];seed=a.get('seed',2731)
    rng=random.Random(seed);torch.manual_seed(seed)
    net=T.Net(model)
    enc=torch.load(X/(a['cache']+'.pt'),weights_only=False)
    # 'np' is prompt length; the neutral distribution uses 'np2' in the cache.
    d=torch.load(a['init'],weights_only=False)
    layers=[8,16,24];means=d.get('mean_norm') or {l:float(v.norm()) for l,v in d['vecs'].items()}
    ref={l:d['vecs'][l].to('cuda').float()*a.get('init_scale',1.) for l in layers}
    unit={l:means[l]/math.sqrt(len(ref[l])) for l in layers}
    base={l:v/unit[l] for l,v in ref.items()}
    u={l:base[l].detach().clone().requires_grad_() for l in layers}
    note=lambda *x: print(*x,flush=True,file=log)
    log=open(str(out)+'.log','w')
    note('args',json.dumps(a));note('data',collections.Counter(r['src'] for r in enc))
    stamp=hashlib.sha256(Path(a['init']).read_bytes()).hexdigest()+':'+str(float(a.get('init_scale',1.)))
    if not all(e.get('actor_id')==stamp and 'bp' in e for e in enc):
        actor_cache(net,enc,ref,a.get('budget',4600)*2)
    weights(enc,a)
    opt=torch.optim.Adam(list(u.values()),lr=a.get('lr',.012),betas=(.9,.99))
    steps=a.get('steps',320);step=0
    ema={l:x.detach().clone() for l,x in u.items()}
    def save(label,obj):
        atomic(dict(vecs={l:(v.detach()*unit[l]).cpu().float() for l,v in obj.items()},
                    mean_norm=means,args=a,extra=dict(step=step)),str(out)+'.'+label+'.pt')
    begin=time.time();hist=[]
    while step<steps:
        for ix in batches(enc,a.get('budget',4600),rng=rng):
            if step>=steps:break
            ids,m,b,t,yt=coll(enc,ix,'ids','cuda')
            warm=a.get('warmup',15);progress=max(0,(step-warm)/max(1,steps-warm))
            lr=a.get('lr',.012)*min(1,(step+1)/warm)*(.12+.88*(1+math.cos(math.pi*progress))*.5)
            opt.param_groups[0]['lr']=lr
            v={l:u[l]*unit[l] for l in layers}
            hh,_=net.hidden(ids,v,m,use_cp=True)
            loss=mixloss(net,hh[b,t],enc,ix,yt)
            reg=sum((u[l]-base[l]).square().mean() for l in layers)*a.get('l2',.08)
            opt.zero_grad(set_to_none=True);(loss+reg).backward()
            torch.nn.utils.clip_grad_norm_(list(u.values()),1.0)
            opt.step()
            with torch.no_grad():
                decay=min(a.get('ema',.97),(1+step)/(7+step))
                for l in layers:ema[l].lerp_(u[l].detach(),1.-decay)
            step+=1;hist.append(float(loss.detach()))
            if step%20==0 or step==steps:
                note('step',step,'loss',round(sum(hist)/len(hist),4),'sec/step',round((time.time()-begin)/step,2),'delta',
                     {l:round(float((u[l]-base[l]).norm()/math.sqrt(len(u[l]))),3) for l in layers})
                hist.clear()
            if step%100==0 or step==steps:save('last',ema)
    save('instant',u)
    log.close()
    del enc,ref,base,u,opt,ema
    torch.cuda.empty_cache()
    return a['name']
def run(model,tok,j,steer):
    if j['task']=='cache':return mkcache(model,tok,j,steer)
    return fit(model,tok,j,steer)
