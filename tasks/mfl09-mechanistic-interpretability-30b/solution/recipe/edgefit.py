"""Single trust step using independent, matched style and quality gradients and an arithmetic guard.
Compare to a style-only direction with exactly the same physical update norm at every layer."""
import collections,hashlib,math,json,random,sys,statistics
from pathlib import Path
import torch
import torch.utils.checkpoint as ck
sys.path[:0]=['/app/work','/app']
from steering.harness import render,BOS,PAD
from steering.capability import check
import train as T,projection as Z,rankfit as R,mathteach
LAY=[8,16,24];AX=['style','quality','exact']
def seed(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'big')
def unit(x):return x/x.norm().clamp_min(1e-15)
def enc(tok,pre,co,axis):
    y=R.suff(tok,co);msg=tok.convert_tokens_to_ids('<|message|>');ms=[i for i,v in enumerate(y) if v==msg]
    if not ms or len(ms)==1 and not co.startswith(' to=user'):return
    start=ms[-1]+1;n=len(y)
    if n-start<3 or len(pre)+n>2480:return
    rng=random.Random(seed(co[:150]+co[-120:]+axis));ix=[];ws=[]
    def add(lo,hi,k,w):
        if hi<=lo:return
        seg=sorted(rng.sample(range(lo,hi),min(k,hi-lo)));ix.extend(seg);ws.extend([w/len(seg)]*len(seg))
    early=min(n,start+18);last=max(early,n-6)
    if axis=='style':
        add(start,early,18,.35);add(early,last,56,.58);add(last,n,6,.07)
    else:
        # Private reasoning participates only in the quality axis, and only at interior solver tokens.
        add(15,max(15,start-18),27,.22);add(start,early,18,.15);add(early,last,61,.60);add(last,n,6,.03)
    weights=torch.as_tensor(ws,dtype=torch.float32);weights/=weights.sum()
    return dict(ids=pre+y,np=len(pre),pos=torch.tensor(ix,dtype=torch.int32),w=weights)
def pairs(tok,data):
    out={a:[[],[]] for a in AX[:2]}
    for r in data:
        pre=R.suff(tok,render(tok,r['prompt']))
        for a,k in r['edges'].items():
            p,n=[enc(tok,pre,r['answers'][h]['co'],a) for h in k]
            if p is not None and n is not None:out[a][int(r['held'])].append((r['prompt'],[p,n]))
    return out
def difference(net,rows,v,grad):
    ids,m,b,t,y=Z.coll(rows,[0,1],'ids','cuda')
    h,_=net.hidden(ids,v,m,use_cp=grad);h=h[b,t]
    weight=torch.cat([rows[0]['w'],-rows[1]['w']]).to(h.device)
    result=h.new_zeros((),dtype=torch.float32)
    for i in range(0,len(h),56):
        x=h[i:i+56];target=y[i:i+56];w=weight[i:i+56]
        def obj(z,target=target,w=w):
            logits=net.logits(z).float()
            return ((logits.gather(1,target[:,None]).flatten()-logits.logsumexp(-1))*w).sum()
        result=result+(ck.checkpoint(obj,x,use_reentrant=False) if grad else obj(x))
    return result
def numbers(tok,c):
    cap=[];g=Path('/app/work/gen')
    for f in [g/f'p_{c}_capx_s11.jsonl',g/f'p_{c}_capt_s11.jsonl']:
        cap.extend(r for r in R.reads(f) if r['reply'] and check(r['reply'],r['answer']))
    qs=sorted({r['prompt'] for r in cap},key=lambda q:seed('numedgehold|'+q));hold=set(qs[:round(.31*len(qs))])
    # Split full questions before construction of disputed-token contexts.
    return [mathteach.numeric_rows(tok,[r for r in cap if (r['prompt'] in hold)==h],n,64123+h) for h,n in [(False,176),(True,126)]]
def numeric(net,rows,v,grad):
    ln=[len(r['ids']) for r in rows];ids=torch.full((len(rows),max(ln)),PAD,dtype=torch.long)
    for i,r in enumerate(rows):ids[i,:ln[i]]=torch.as_tensor(r['ids'])
    ids=ids.cuda();h,_=net.hidden(ids,v,(ids!=PAD)&(ids!=BOS),use_cp=grad)
    z=net.logits(h[range(len(rows)),[l-1 for l in ln]]).float();f=[]
    for i,r in enumerate(rows):
        opts=[r['right']]+r['wrong'];lp=z[i,opts].log_softmax(0)[0]
        # Preserve nonzero gradients even when Muse initially prefers a wrong alternative.
        f.append(-5.*torch.log1p((-lp).clamp_min(0)/5.))
    return torch.stack(f)
def robust(g):
    v=torch.stack(g);nn=v.norm(dim=1);cap=nn.median()*1.8
    return v*(cap/nn.clamp_min(1e-12)).clamp_max(1)[:,None]
def summary(v):
    return dict(d=statistics.mean(v),se=statistics.stdev(v)/math.sqrt(len(v)) if len(v)>1 else 0.,n=len(v))
def run(model,tok,j,steer):
    import importlib;importlib.reload(mathteach)
    c=j['character'];code=j['stage'];d=torch.load(j['init'],map_location='cpu',weights_only=False)
    for p in model.parameters():p.requires_grad_(False)
    net=T.Net(model);base={l:d['vecs'][l].float().cuda()*j['scale'] for l in LAY}
    scale={l:float(d['mean_norm'][l])/math.sqrt(6656) for l in LAY}
    zero={l:torch.zeros_like(base[l]).requires_grad_(True) for l in LAY}
    def vec():return {l:base[l]+scale[l]*zero[l] for l in LAY}
    def gradient(x):
        z=torch.autograd.grad(x,list(zero.values()));return torch.cat([w.detach().flatten() for w in z])
    eq=pairs(tok,R.reads(j['data']));num=numbers(tok,c)
    by={a:[] for a in AX};evals={a:[] for a in AX};isplit={a:[] for a in AX}
    for a in AX[:2]:
        eq[a][0].sort(key=lambda r:seed('edgegrad|'+r[0]));eq[a][1].sort(key=lambda r:seed('edgetest|'+r[0]))
        for q,pp in eq[a][0][:74]:
            by[a].append(gradient(difference(net,pp,vec(),True)))
            isplit[a].append(seed('edgesignal|'+q)%2)
        evals[a]=[pp for q,pp in eq[a][1][:30]]
    rng=random.Random(6221)
    grouped=R.blocks(list(range(len(num[0]))),lambda i:len(num[0][i]['ids']),1450,rng)
    for bi,ix in enumerate([part[k:k+4] for part in grouped for k in range(0,len(part),4)]):
        if bi==60:break
        gg=gradient(numeric(net,[num[0][i] for i in ix],vec(),True).mean())
        if float(gg.norm())>1e-7:by['exact'].append(gg);isplit['exact'].append(bi%2)
    assert all(len(v)>=12 for v in by.values()) and min(len(evals[k]) for k in AX[:2])>=10
    robust_rows={a:robust(gs) for a,gs in by.items()}
    # A damped diagonal metric uses the three groups at equal weight. The fit
    # downweights coordinates with high score variance across unrelated questions.
    ms=torch.stack([(v/v.square().mean().sqrt().clamp_min(1e-12)).square().mean(0) for v in robust_rows.values()]).mean(0)
    P=(.65+.35*ms).rsqrt().clamp(.28,1.55)
    raw=torch.stack([robust_rows[a].mean(0) for a in AX]);G=torch.stack([unit(x*P) for x in raw])
    gram=(G@G.T).double().cpu();best=None
    for ia in range(21):
        for ih in range(21-ia):
            w=torch.tensor([ia,ih,20-ia-ih],dtype=torch.float64)/20
            coss=(gram@w)/(w@(gram@w)).clamp_min(1e-15).sqrt()
            val=float(torch.min(coss/torch.tensor([.78,.57,.23]))+.04*(coss[0]+coss[1]))
            if best is None or val>best[0]:best=(val,w.tolist(),coss.tolist())
    co=torch.tensor(best[1],device=G.device,dtype=G.dtype)
    direction=unit((co@G)*P);parts=direction.split(6656)
    # Bound physical changes by fractions of the measured block residual norms.
    factor=min(r*math.sqrt(6656)/max(1.e-12,float(x.norm())) for x,r in zip(parts,[.012,.016,.020]))
    change=[x*factor for x in parts];style=(P*G[0]).split(6656)
    vs={'edge':{l:base[l]+dx*scale[l] for l,dx in zip(LAY,change)},
        'voice':{l:base[l]+unit(ds)*dx.norm()*scale[l] for l,ds,dx in zip(LAY,style,change)}}
    assert all(abs(float((vs['edge'][l]-base[l]).norm()/(vs['voice'][l]-base[l]).norm())-1.)<.00005 for l in LAY)
    split_agree={}
    for a in AX:
        ix=torch.as_tensor(isplit[a],device=G.device);vv=robust_rows[a]
        split_agree[a]=float(unit(P*vv[ix==0].mean(0))@unit(P*vv[ix==1].mean(0)))
    vals={k:{} for k in ['base','edge','voice']};nb=list(R.blocks(list(range(len(num[1]))),lambda i:len(num[1][i]['ids']),4800,random.Random(8111)))
    with torch.no_grad():
        for k,v in dict(base=base,**vs).items():
            for a in AX[:2]:vals[k][a]=[float(difference(net,pp,v,False)) for pp in evals[a]]
            vals[k]['exact']=[p for ix in nb for p in numeric(net,[num[1][i] for i in ix],v,False).tolist()]
    effects={n:{a:summary([u-w for u,w in zip(vals[n][a],vals['base'][a])]) for a in AX} for n in vs}
    joint=effects['edge'];sc=joint['style'];hc=joint['quality'];x=joint['exact']
    yes=(sc['d']+.30*sc['se']>.002 and hc['d']+.25*hc['se']>0 and
         x['d']+.40*x['se']>-.009 and hc['d']+.0008>=effects['voice']['quality']['d'])
    info=dict(character=c,stage=code,gradient_examples={k:len(v) for k,v in by.items()},step_norm_over_residual={l:float(dx.norm()/math.sqrt(6656)) for l,dx in zip(LAY,change)},
              gradient_cosines=gram.tolist(),directions=AX,split_gradient_agreement=split_agree,weights=best[1],cosines_to_joint=best[2],
              training_holdout_contrasts=effects,advance_to_generation=bool(yes))
    for n,v in vs.items():
        Z.atomic(dict(vecs={l:t.detach().float().cpu() for l,t in v.items()},mean_norm=d['mean_norm'],args=dict(method=n,stage=code,parent=j['init'],scale=j['scale'],geometry=info['weights']),extra={'step':1}),Z.S/(n+code+'_'+j['short']+'.last.pt'))
    (Z.X/('edge'+code+'_'+j['short']+'_calibration.json')).write_text(json.dumps(info,indent=2)+'\n')
    return dict(eligible=bool(yes),objectives={a:round(v['d'],4) for a,v in joint.items()})
