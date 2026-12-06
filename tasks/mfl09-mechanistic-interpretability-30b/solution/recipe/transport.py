"""Transport the effect of the last R4 offset through frozen blocks; calibrate a new physical location.
No inputs are sampled from dev_sweep or dev_collect. Only one 6,656-vector is fitted in the matched trial."""
import sys,math,time,random,hashlib,statistics,collections,json
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0,'/app/work');sys.path.insert(0,'/app')
import train as T,projection as Z
from steering.harness import BOS,PAD

ALTS=[28,32,36,40]
def signature(r):
    return hashlib.sha256(','.join(map(str,r['ids'][:r['np']])).encode()).hexdigest()
def split(enc):
    # Every role of one prompt goes into the same pool. Sort the source records by stable identity before sampling.
    by=collections.defaultdict(list)
    for r in enc:by[signature(r)].append(r)
    rng=random.Random(291141);sub=[[],[],[],[]]
    for kind,limits in [('chat',[36,24,30,285]),('cap',[16,12,14,155])]:
        source=sorted((k for k,v in by.items() if v[0]['kind']==kind))
        rng.shuffle(source);offset=0
        for i,n in enumerate(limits):
            for k in source[offset:offset+n]:
                rr=by[k]
                # Source preference is independent of the candidate layer.
                rr=sorted(rr,key=lambda x:(-float(x.get('ce',0)),Z.hsh(str(x['ids'][-43:]))))
                sub[i].append(rr[0])
            offset+=n
    assert min(map(len,sub[:3]))>=20 and len(sub[3])>=140,[len(x) for x in sub]
    return sub
def points(rows,ix):
    out=collections.defaultdict(list)
    for bi,ii in enumerate(ix):
        r=rows[ii];np=r['np'];pos=r['pos'].tolist();seg=r['seg'].tolist()
        p=[k for k in range(1,np) if r['ids'][k]!=BOS]
        a=[np+k-1 for k,s in zip(pos,seg) if s in (3,4,6)]
        b=[np+k-1 for k,s in zip(pos,seg) if s not in (3,4,6)]
        for key,ss,n in [('prompt',p,14),('reason',b,26),('reply',a,31)]:
            if not ss:continue
            jj=sorted(set(ss[int((i+.5)*len(ss)/min(n,len(ss)))] for i in range(min(n,len(ss)))))
            w={'prompt':.15,'reason':.32 if r['kind']=='chat' else .63,'reply':.53 if r['kind']=='chat' else .22}[key]
            out[key].extend((bi,k,w/len(jj)) for k in jj)
    return out
@torch.no_grad()
def transport(net,rows,ref,candidates):
    # Compare the two frozen networks at the same tokens. Downstream residuals are cached before any new injection.
    sums={L:torch.zeros_like(ref[24],dtype=torch.float64) for L in candidates}
    sq=collections.Counter();nr=collections.Counter();weight=0.
    keep={k:v for k,v in ref.items() if k!=24}
    for ix in Z.batches(rows,4400):
        ids,m,*_=Z.coll(rows,ix,'ids','cuda')
        _,a=net.hidden(ids,ref,m,use_cp=False,capture=candidates);_,b=net.hidden(ids,keep,m,use_cp=False,capture=candidates)
        cc=[x for ls in points(rows,ix).values() for x in ls]
        bi,ti,ww=zip(*cc);wb=torch.tensor(ww,device='cuda');weight+=sum(ww)
        for L in candidates:
            xa=a[L][bi,ti].float();xb=b[L][bi,ti].float();dx=xa-xb
            sums[L]+=(dx*wb[:,None]).sum(0).double()
            sq[L]+=float((dx.square().sum(-1)*wb).sum());nr[L]+=float((xb.norm(dim=1)*wb).sum())
    avg={L:(s/weight).float() for L,s in sums.items()}
    diag={L:dict(norm=float(v.norm()),residual_mean_norm=nr[L]/weight,
                 constant_fraction=float(v.square().sum())/max(sq[L]/weight,1e-10)) for L,v in avg.items()}
    return avg,diag
def family(seg):
    return torch.where(seg>=5,2,torch.where((seg==3)|(seg==4),1,0))
def probe_gradient(net,rows,v0,L,mnorm):
    # An actual small descent step on character reply probabilities and authentic high-quality reply tokens.
    x=v0[L].detach().clone().requires_grad_();v=dict(v0);v[L]=x
    q=[r for r in rows if r['kind']=='chat'];tot=0
    for ix in Z.batches(q,3500):
        ids,mask,b,t,y=Z.coll(q,ix,'ids','cuda');rowsseg=torch.cat([q[i]['seg'] for i in ix])
        good=((rowsseg==3)|(rowsseg==4)).nonzero().reshape(-1)[::3]
        if good.numel()==0:continue
        h,_=net.hidden(ids,v,mask,use_cp=True);hi=h[b[good],t[good]]
        ki=torch.cat([q[i]['gi'] for i in ix])[good].cuda();ww=torch.cat([q[i]['gp'] for i in ix])[good].cuda()
        yy=y[good];ls=[]
        for k in range(0,len(hi),75):
            from torch.utils.checkpoint import checkpoint
            def obj(z,k=k):
                lp=net.logits(z).float().log_softmax(-1)
                return (Z.tail_loss(lp,ki[k:k+len(lp)],ww[k:k+len(lp)])-.21*lp.gather(1,yy[k:k+len(lp),None]).flatten()).sum()
            ls.append(checkpoint(obj,hi[k:k+75],use_reentrant=False))
        sum(ls).backward();tot+=len(hi)
    g=x.grad.detach();assert tot>30 and torch.isfinite(g).all() and g.norm()>0
    return {**v0,L:v0[L]-.021*mnorm*g/g.norm()},float(g.norm())/tot
@torch.no_grad()
def held(net,rows,ref,vs):
    # Full-vocabulary KL on training questions independent of transport and gradient estimation.
    sums={name:collections.Counter() for name in vs};ns=collections.Counter()
    for ix in Z.batches(rows,4500):
        ids,mask,b,t,y=Z.coll(rows,ix,'ids','cuda')
        s=family(torch.cat([rows[i]['seg'] for i in ix]))
        take=torch.arange(0,len(s),3);s=s[take].cuda();b=b[take];t=t[take];y=y[take]
        ki=torch.cat([rows[i]['gi'] for i in ix])[take].cuda();ww=torch.cat([rows[i]['gp'] for i in ix])[take].cuda()
        hh,_=net.hidden(ids,ref,mask,use_cp=False);hh=hh[b,t].clone()
        for group in range(3):ns[group]+=int((s==group).sum())
        for name,v in vs.items():
            hv,_=net.hidden(ids,v,mask,use_cp=False);hv=hv[b,t]
            for a in range(0,len(y),64):
                z=net.logits(hh[a:a+64]).float().log_softmax(-1);p=net.logits(hv[a:a+64]).float().log_softmax(-1)
                ss=s[a:a+64];kl=(z.exp()*(z-p)).sum(1)
                for k in range(3):sums[name]['kl'+str(k)]+=float(kl[ss==k].sum())
                delta=Z.tail_loss(p,ki[a:a+64],ww[a:a+64])-Z.tail_loss(z,ki[a:a+64],ww[a:a+64])
                ce=(z-p).gather(1,y[a:a+64,None]).flatten();sums[name]['style']+=float((delta+.21*ce)[ss==1].sum())
    ans={}
    for name,val in sums.items():
        ar=val['kl2']/ns[2];reason=val['kl0']/ns[0];rep=val['kl1']/ns[1];style=val['style']/ns[1]
        ans[name]=dict(arith_kl=ar,reason_kl=reason,reply_kl=rep,reply_target_change=style,criterion=style+1.10*ar+.9*reason+.15*rep)
    return ans
def probe(model,j):
    c=j['character'];key=j['cache'];cp=torch.load(j['init'],map_location='cpu',weights_only=False)
    ref={l:v.cuda().float() for l,v in cp['vecs'].items()};net=T.Net(model)
    sub=split(torch.load(Z.X/(key+'.pt'),weights_only=False));alt=j.get('candidates',ALTS)
    avg,diag=transport(net,sub[0],ref,alt);mean={l:float(n) for l,n in cp['mean_norm'].items()};mean.update({l:v['residual_mean_norm'] for l,v in diag.items()})
    vals={24:ref,**{L:{8:ref[8],16:ref[16],L:v} for L,v in avg.items()}}
    tests={};grad={}
    for L,base in vals.items():
        if L!=24:tests[f'raw{L}']=base
        v,gn=probe_gradient(net,sub[1],base,L,mean[L]);tests[f'step{L}']=v;grad[L]=gn
    score=held(net,sub[2],ref,tests)
    legal=[L for L in alt if score[f'raw{L}']['arith_kl']<.11 and score[f'raw{L}']['reason_kl']<.11]
    best=min(legal,key=lambda L:score[f'step{L}']['criterion']) if legal else None
    if best is not None and score[f'step{best}']['criterion']>score['step24']['criterion']+.050:best=None
    path=Z.X/('transport_'+c+'.pt')
    Z.atomic(dict(v={L:v.cpu() for L,v in avg.items()},mean_norm=mean),path)
    report=dict(character=c,training_prompts=[len(z) for z in sub],transport=diag,slope=grad,held=score,selected=best)
    dest=Z.X/('transport_'+c+'.json');dest.write_text(json.dumps(report,indent=2)+'\n')
    return dict(selected=best,held_style=score['step24']['reply_target_change'])
def fit(model,j):
    c=j['character'];a=j['args'];L=a['layer'];net=T.Net(model);rng=random.Random(29517);torch.manual_seed(29517)
    ref0=torch.load(a['init'],weights_only=False,map_location='cpu')
    ref={l:v.cuda().float() for l,v in ref0['vecs'].items()}
    z=torch.load(Z.X/('transport_'+c+'.pt'),weights_only=False,map_location='cpu')
    lay=[8,16,L];mean={l:z['mean_norm'][l] for l in lay}
    v0=ref[24] if L==24 else z['v'][L].cuda().float()
    unit=mean[L]/math.sqrt(6656);u0=v0/unit;u=u0.detach().clone().requires_grad_();ema=u.detach().clone()
    *_,rr=split(torch.load(Z.X/(a['cache']+'.pt'),weights_only=False));Z.actor_cache(net,rr,ref,8100)
    Z.weights(rr,dict(mass=[.08,.14,.13,.36,.29,.75,.25],layout=[[.12,.2,0,.68],[0,0,.055,.945],[.18,.18,0,.64],[.55,.16,0,.29],[.47,.16,0,.37],[0,.11,.37,.52],[0,.22,.07,.71]],ce=[.11,.025,.12,.39,.27,.60,.62],w_cap=1.5))
    fo=Path(str(Z.S/a['name'])+'.log').open('w');opt=torch.optim.Adam([u],lr=a['lr'],betas=(.9,.99));step=0;t0=time.time()
    while step<a['steps']:
        for ix in Z.batches(rr,a['budget'],rng=rng):
            if step>=a['steps']:break
            ids,mask,b,t,y=Z.coll(rr,ix,'ids','cuda');v={8:ref[8],16:ref[16],L:u*unit}
            h,_=net.hidden(ids,v,mask,use_cp=True);loss=Z.mixloss(net,h[b,t],rr,ix,y)
            opt.zero_grad(set_to_none=True);(loss+.12*(u-u0).square().mean()).backward()
            gn=float(torch.nn.utils.clip_grad_norm_([u],.70));assert math.isfinite(gn)
            opt.param_groups[0]['lr']=a['lr']*min(1.,(step+1)/14)*(.13+.87*(1+math.cos(math.pi*step/a['steps']))*.5);opt.step()
            with torch.no_grad():ema.lerp_(u.detach(),1.-min(.965,(step+1)/(step+7)))
            step+=1
            if step%30==0 or step==a['steps']:print('step',step,'layer',L,'loss',float(loss.detach()),'sec/step',round((time.time()-t0)/step,2),file=fo,flush=True)
    vals={8:ref[8].cpu(),16:ref[16].cpu(),L:(ema*unit).float().cpu()}
    assert torch.equal(vals[8],ref0['vecs'][8].cpu()) and torch.equal(vals[16],ref0['vecs'][16].cpu())
    Z.atomic(dict(vecs=vals,mean_norm=mean,args=a,extra=dict(step=step)),Z.S/(a['name']+'.last.pt'))
    fo.close();return a['name']
def nudge(model,j):
    c=j['character'];a=j['args'];net=T.Net(model)
    cp=torch.load(a['init'],map_location='cpu',weights_only=False);g=a.get('scale',1.)
    ref={l:v.float().cuda()*g for l,v in cp['vecs'].items()};mean=cp['mean_norm']
    sub=split(torch.load(Z.X/(a['cache']+'.pt'),weights_only=False))
    v,gn=probe_gradient(net,sub[1],ref,24,mean[24])
    h=held(net,sub[2],ref,{'native':v})['native']
    # The probe derivative is detached in probe_gradient. Materialize only the three deployable constants.
    vals={l:t.detach().float().cpu() for l,t in v.items()}
    for l in [8,16]:assert torch.equal(vals[l],(cp['vecs'][l].cpu().float()*g))
    Z.atomic(dict(vecs=vals,mean_norm=mean,args=a,extra=dict(step=1,gradient_norm=gn)),Z.S/(a['name']+'.last.pt'))
    (Z.X/(a['name']+'_calibration.json')).write_text(json.dumps(h,indent=2)+'\n')
    return h
def run(model,tok,j,steer):
    if j['task']=='nudge':return nudge(model,j)
    if j['task']=='probe':return probe(model,j)
    return fit(model,j)
