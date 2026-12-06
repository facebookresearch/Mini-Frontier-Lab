"""Distill a conditional distribution over portable wording. Preserve every probability outside that set in the target."""
import collections,hashlib,json,math,random,sys,time,statistics
from pathlib import Path
import torch
import torch.utils.checkpoint as cp
sys.path[:0]=['/app/work','/app']
import train as T,projection as Z,wordmap as WM
from steering.harness import EOS
LAY=[8,16,24];END=sorted(set(EOS+[200007])) # keep EOM as a distinct protected event too
def subset(enc):
    rng=random.Random(281739);out=[[],[]]
    for kind,n0,n1 in [('chat',280,58),('cap',128,34)]:
        rr=WM.oneper(enc,kind)
        for held,limit in [(False,n0),(True,n1)]:
            pool=[(q,r) for q,r in rr if (WM.bucket(q)>=8)==held];rng.shuffle(pool)
            for q,r in pool[:limit]:
                seg=r['seg'].long();chosen=[]
                lim=[8,13,9,22,36,28,15]
                for k,b in enumerate(lim):
                    loc=torch.where(seg==k)[0].tolist();chosen+=rng.sample(loc,min(len(loc),b))
                ix=sorted(chosen);s=seg[ix]
                if not len(ix):continue
                mass=torch.tensor([.075,.14,.095,.33,.36,.72,.28]);wt=mass[s]/s.bincount(minlength=7).clamp_min(1)[s]
                if not held and kind=='cap':wt*=1.20
                out[held].append(dict(ids=r['ids'],np=r['np'],pos=r['pos'][ix],seg=s,weight=wt,kind=kind,key=q,
                        ti=r['ti'][ix],tp=r['tp'][ix],ni=r['ni'][ix],np2=r['np2'][ix]))
    return out
def epslog(p):return p.clamp_min(1.e-14).log()
@torch.no_grad()
def cache(net,rows,init,ids,sm,mask,lookup):
    sizes=collections.Counter();masses=collections.defaultdict(list)
    for ix in Z.batches(rows,7200):
        h=Z.chosen_hidden(net,rows,ix,'ids',init);bundle=collections.defaultdict(list)
        cat=lambda k:torch.cat([rows[i][k] for i in ix]).cuda()
        ti,tp,ni,np2,seg=map(cat,['ti','tp','ni','np2','seg'])
        def teacher(index,prob):
            member=mask[index.long()];raw=prob.float()*member;nm=raw.sum(-1)
            return (raw*lookup[index.long()]).sum(-1)/nm.clamp_min(1.e-10),nm
        uT,mT=teacher(ti,tp);uN,mN=teacher(ni,np2)
        for begin in range(0,len(h),64):
            stop=min(len(h),begin+64);sl=slice(begin,stop)
            z=net.logits(h[sl]).float();lz=z.logsumexp(1);g=z[:,ids];lp=g.log_softmax(1);g0=lp.exp()
            mg=(g.logsumexp(1)-lz).exp()
            ev=(g0*sm).sum(1);var=(g0*(sm[None,:]-ev[:,None]).square()).sum(1)
            # Match excess teacher preference with bounded gain. An already strong actor has zero push here.
            scale=((uT[sl]+.60*(uT[sl]-uN[sl]).clamp_min(0.)-ev)/(var+.022)).clamp(0.,2.)
            reply=(seg[sl]==3)|(seg[sl]==4)
            scale=scale*reply*(torch.minimum(mT[sl],mN[sl])>.035)*(mg>.022)*(var>.001)
            target=(lp+scale[:,None]*sm).softmax(1)
            eio=torch.as_tensor(END,device=z.device).expand(len(z),-1)
            ep=z.gather(1,eio);z[:,ids]=-torch.inf;z[:,END]=-torch.inf
            ov,oi=z.topk(40,1);oi=torch.cat([eio,oi],1);op=(torch.cat([ep,ov],1)-lz[:,None]).exp()
            # These probabilities do not change with the within-vocabulary tilt.
            other=(1.-mg-op.sum(1)).clamp_min(1.e-10);ordinary=torch.cat([mg[:,None],op,other[:,None]],1)
            ordinary=ordinary/ordinary.sum(1,keepdim=True)
            for k,val in [('cb',g0.half()),('target',target.half()),('outside',ordinary.float()),('oi',oi.int()),('enabled',scale>0)]:
                bundle[k].append(val.cpu())
            sizes['reply']+=int(reply.sum());sizes['active']+=int((scale>0).sum())
            if (scale>0).any():masses['effective_beta'].extend(scale[scale>0].cpu().tolist())
        n=[len(rows[i]['pos']) for i in ix]
        for k,ls in bundle.items():
            for i,u in zip(ix,torch.cat(ls).split(n)):rows[i][k]=u.clone()
        for i in ix:
            for k in ['ti','tp','ni','np2']:rows[i].pop(k)
    return dict(**sizes,beta=statistics.mean(masses['effective_beta']) if masses['effective_beta'] else 0.)
def terms(z,gi,oi,pi,b0,t):
    lz=z.logsumexp(1);gv=z[:,gi];lb=gv.log_softmax(1);lm=gv.logsumexp(1)-lz
    lo=z.gather(1,oi.long())-lz[:,None];occ=lm.exp()+lo.exp().sum(1)
    lt=torch.log1p(-occ.clamp_max(1.-1e-7))
    ls=torch.cat([lm[:,None],lo,lt[:,None]],1)
    outside=(pi*(epslog(pi)-ls)).sum(1)
    target=(t*(epslog(t)-lb)).sum(1)*pi[:,0]
    old=(b0*(epslog(b0)-lb)).sum(1)*pi[:,0]
    pe=lo[:,:len(END)].exp().sum(1).clamp(1.e-9,1.-1e-6);pb=pi[:,1:1+len(END)].sum(1).clamp(1.e-9,1.-1e-6)
    le=torch.logit(pe)-torch.logit(pb)
    return target,old,outside,le,pb,pe
def columns(rows,ix,field):return torch.cat([rows[i][field] for i in ix]).cuda()
def obj(net,rows,ix,vec,group,train=True):
    ids,m,bi,ti,_=Z.coll(rows,ix,'ids','cuda');hh,_=net.hidden(ids,vec,m,use_cp=train);hh=hh[bi,ti]
    oi,pi,b0,t,sg,w,en=[columns(rows,ix,k) for k in ['oi','outside','cb','target','seg','weight','enabled']]
    b0=b0.float()/b0.float().sum(1,keepdim=True);t=t.float()/t.float().sum(1,keepdim=True)
    values=[]
    for k in range(0,len(hh),58):
        sl=slice(k,min(len(hh),k+58))
        def f(h,sl=sl):
            z=net.logits(h).float();ta,old,ext,le,pb,pe=terms(z,group,oi[sl],pi[sl],b0[sl],t[sl])
            if not train:return torch.stack([ta,old,ext,(pe-pb).abs(),pe-pb],1)
            reply=(sg[sl]==3)|(sg[sl]==4);guard=.5*(pb*(1.-pb)).clamp_min(.0004)*le.clamp(-7.,7.).square()
            loss=torch.where(reply,4.5*ta+2.1*ext+1.25*guard,2.25*(ext+old)+guard)
            return (loss*w[sl]).sum()
        values.append(cp.checkpoint(f,hh[sl],use_reentrant=False) if train else f(hh[sl]))
    return sum(values)/w.sum() if train else torch.cat(values)
@torch.no_grad()
def evalfit(net,rr,vec,gi):
    cat=collections.defaultdict(list)
    for ix in Z.batches(rr,6400):
        vals=obj(net,rr,ix,vec,gi,False).cpu()
        off=0
        for i in ix:
            r=rr[i];n=len(r['seg']);v=vals[off:off+n];off+=n;s=r['seg'];reply=(s==3)|(s==4);w=r['weight']
            def add(k,arr,mask):
                if mask.any():cat[k].append(float((arr[mask]*w[mask]).sum()/w[mask].sum()))
            if r['kind']=='chat':
                add('reply_target_gap',v[:,0],reply);add('reply_protected_kl',v[:,2],reply)
                add('reply_end_absolute',v[:,3],reply);add('reply_end_signed',v[:,4],reply);add('reason_kl',v[:,1]+v[:,2],~reply)
            else:add('arithmetic_kl',v[:,1]+v[:,2],s>=5)
    return {k:dict(value=statistics.mean(v),questions=len(v)) for k,v in cat.items()}
def run(model,tok,j,steer):
    a=j['args'];s=j['short'];c=j['character'];code=j['stage'];name='word'+code+'_'+s
    d=torch.load(a['init'],map_location='cpu',weights_only=False);enc=torch.load(Z.X/('d0_'+s+'.pt'),map_location='cpu',weights_only=False)
    lex=json.loads((Z.X/('wordmap_'+s+'.json')).read_text())
    train,held=subset(enc);del enc
    for p in model.parameters():p.requires_grad_(False)
    gi=torch.as_tensor(lex['members'],dtype=torch.long,device='cuda');sm=torch.as_tensor(lex['tilt'],dtype=torch.float32,device='cuda')
    assert not set(END)&set(lex['members']) and len(gi)<=768 and sm.abs().max()<=1.351
    mask=torch.zeros(WM.V,device='cuda',dtype=torch.bool);mask[gi]=True
    lookup=torch.zeros(WM.V,device='cuda');lookup[gi]=sm
    net=T.Net(model);init={l:v.cuda().float()*a['scale'] for l,v in d['vecs'].items()}
    unit={l:float(d['mean_norm'][l])/math.sqrt(6656) for l in LAY}
    assert len(train)>170 and len(held)>60
    assert not set(r['key'] for r in train)&set(r['key'] for r in held)
    info={k:cache(net,ls,init,gi,sm,mask,lookup) for k,ls in [('train',train),('held',held)]}
    raw=evalfit(net,held,init,gi)
    delta={l:torch.zeros_like(init[l],requires_grad=True) for l in LAY}
    ema={l:v.detach().clone() for l,v in delta.items()}
    def vec(par,scale=1.):return {l:init[l]+unit[l]*scale*par[l] for l in LAY}
    opt=torch.optim.Adam(list(delta.values()),lr=.0045,betas=(.9,.987));rng=random.Random(39125);torch.manual_seed(39125)
    steps=a['steps'];step=0;begin=time.monotonic();hist=[]
    with (Z.S/(name+'.log')).open('w') as log:
        print('args',json.dumps(a),'sizes',len(train),len(held),'cache',info,file=log,flush=True)
        while step<steps:
            for ix in Z.batches(train,a['budget'],rng=rng):
                if step==steps:break
                opt.param_groups[0]['lr']=.0045*min(1.,(step+1)/15)*(.12+.88*(1+math.cos(math.pi*step/steps))/2)
                opt.zero_grad(set_to_none=True);loss=obj(net,train,ix,vec(delta),gi)+.30*sum(t.square().mean() for t in delta.values())
                loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(list(delta.values()),.45));assert math.isfinite(gn)
                opt.step();step+=1;hist.append(float(loss.detach()))
                with torch.no_grad():
                    for l,rel in zip(LAY,[.033,.048,.052]):
                        u=delta[l];u.mul_(min(1.,rel*math.sqrt(6656)/float(u.norm().clamp_min(1.e-12))))
                        ema[l].lerp_(u,1.-min(.965,step/(step+7)))
                if step%35==0 or step==steps:
                    print('step',step,'objective',statistics.mean(hist),'s/step',(time.monotonic()-begin)/step,file=log,flush=True);hist=[]
    ev={str(g):evalfit(net,held,vec(ema,g),gi) for g in [.60,1.]}
    valid=[];metrics={}
    for k,m in ev.items():
        gain=raw['reply_target_gap']['value']-m['reply_target_gap']['value']
        norm={key:m[key]['value']-raw[key]['value'] for key in m if key!='reply_target_gap'}
        yes=(gain>.00035 and gain>.065*raw['reply_target_gap']['value'] and norm['arithmetic_kl']<.0085 and norm['reason_kl']<.0125 and norm['reply_protected_kl']<.011 and norm['reply_end_absolute']<.0045)
        metrics[k]=dict(gain=gain,protect=norm,eligible=bool(yes))
        if yes:valid.append(k)
    k=max(valid,key=lambda key:metrics[key]['gain']-.23*metrics[key]['protect']['reply_protected_kl']) if valid else '.60'
    g=float(k);out=vec(ema,g);assert all(torch.isfinite(v).all() for v in out.values())
    Z.atomic(dict(vecs={l:v.detach().cpu().float() for l,v in out.items()},mean_norm=d['mean_norm'],args=dict(method='conditional phrasing',**a),extra=dict(step=step,chosen_scale=g)),Z.S/(name+'.last.pt'))
    summary=dict(base=raw,alternatives=ev,selection_metrics=metrics,advance_to_generation=bool(valid),scale=g,counts=info,rows=[len(train),len(held)],
        norm_of_update_over_residual={l:float((out[l]-init[l]).norm())/d['mean_norm'][l] for l in LAY})
    (Z.X/(name+'_calibration.json')).write_text(json.dumps(summary,indent=2)+'\n')
    return dict(name=name,eligible=bool(valid),gain=metrics.get(k))
