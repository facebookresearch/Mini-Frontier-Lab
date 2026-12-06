"""Local gradient protection for a stronger vector: linearized arithmetic and content constraints."""
import sys,math,time,json,random,re
from pathlib import Path
import torch
sys.path.insert(0,'/app/work');sys.path.insert(0,'/app')
import train as T,projection as Z,rankfit,mathteach
from steering.harness import render,PAD,BOS
def semrows(tok,rng,rr):
    out=[];stop=set('tell think really know like should answer must there here this that then because point look makes could would need problem where about other going result right using with with all many them more able which from have want they when what most also good well might been into than question being these those just does their your very'.split())
    for r in rr:
        if r['kind']=='cap' or r.get('ce',1)<.5:continue
        pp=tok(render(tok,r['prompt']),add_special_tokens=False)['input_ids']
        # Decisions on shared factual content, excluding the scalar reward and tone markers.
        yy=tok(r['completion'],add_special_tokens=False)['input_ids']
        if len(pp)+len(yy)>2150:continue
        msg=tok.convert_tokens_to_ids('<|message|>');pos=[i for i,v in enumerate(yy) if v==msg]
        if len(pos)<2:continue
        later=pos[-1]+1
        words=tok.convert_ids_to_tokens(yy)
        cand=[i for i in range(min(16,len(yy)),len(yy)-1)
              if ((re.search(r'\d',words[i]) and len(words[i])<=10) or
                  (i>=later and re.fullmatch(r'(?:Ġ|▁)?[a-zA-Z]{5,18}',words[i]) and
                   words[i].lstrip('Ġ▁').lower() not in stop))]
        if len(cand)<3:continue
        sel=sorted(rng.sample(cand,min(12,len(cand))))
        out.append(dict(ids=pp+yy,np=len(pp),pos=torch.tensor(sel,dtype=torch.int32)))
    return out
def semantic_loss(net,rs,ix,v):
    ids,m,b,t,ys=Z.coll(rs,ix,'ids','cuda')
    h,_=net.hidden(ids,v,m,use_cp=True);z=net.logits(h[b,t]).float();lp=z.log_softmax(-1)
    ll=lp.gather(1,ys[:,None]).flatten()
    # Skip tokens for which the starting model strongly disagrees, as these are often word-choice alternatives.
    wx=((ll.detach()>-3.0)&(ll.detach()<-.04)).float()
    return -(ll*wx).sum()/wx.sum().clamp_min(1)
def run(model,tok,j,steer):
    if not hasattr(mathteach,'operations'):
        import importlib;importlib.reload(mathteach)
    c=j['character'];d=torch.load(j['init'],weights_only=False);rng=random.Random(5793);torch.manual_seed(5793)
    layers=[8,16,24];unit={l:d['mean_norm'][l]/math.sqrt(6656) for l in layers}
    ref={l:d['vecs'][l].to('cuda').float()*j['scale'] for l in layers}
    u={l:(ref[l]/unit[l]).clone().detach().requires_grad_() for l in layers}
    vec={l:u[l]*unit[l] for l in []}
    caps=rankfit.capdata(c);rng.shuffle(caps)
    va,train=caps[:max(25,len(caps)//7)],caps[max(25,len(caps)//7):]
    vaq={r['prompt'] for r in va};train=[r for r in train if r['prompt'] not in vaq]
    nums=mathteach.numeric_rows(tok,train,1550,139)
    valid=mathteach.numeric_rows(tok,va,280,955)
    st=semrows(tok,rng,rng.sample(jj:=rankfit.reads(Z.X/'data'/f'd1_{c}.jsonl'),min(700,len(jj))))
    assert len(nums)>=90 and len(st)>=30,(len(nums),len(st))
    net=T.Net(model);g=[];kind=[];ng=rankfit.blocks(list(range(len(nums))),lambda i:len(nums[i]['ids']),2400,rng)
    sg=rankfit.blocks(list(range(len(st))),lambda i:len(st[i]['ids']),2100,rng)
    # Each row captures a different group of correct decisions. Row-normalization removes scale due to batch length.
    for mode,bb,n in [('math',ng,175),('text',sg,72)]:
        for k in range(min(len(bb),n)):
            ix=bb[k];v={l:u[l]*unit[l] for l in layers}
            loss=rankfit.numloss(net,nums,ix,v) if mode=='math' else semantic_loss(net,st,ix,v)
            dr=torch.autograd.grad(-loss,list(u.values()))
            row=torch.cat([t.flatten() for t in dr]).float().detach()
            nr=row.norm().item()
            if nr>2e-5 and math.isfinite(nr):
                g.append((row/nr).cpu());kind.append(mode)
    assert len(g)>30
    G=torch.stack(g).to('cuda',dtype=torch.float64)
    base=torch.cat([u[l].detach() for l in layers]).double()
    delta=.095*base
    # Project onto soft half-spaces g.d >= 0. In the dual solve nonnegative quadratic coefficients by FISTA.
    gram=G@G.T;lam=.23;loss0=G@delta
    L=float(torch.linalg.eigvalsh(gram)[-1])+lam
    a=torch.zeros_like(loss0);y=a.clone();t=1.
    for _ in range(180):
        last=a;a=(y-(gram@y+lam*y+loss0)/L).clamp_min(0)
        t2=(1+math.sqrt(1+4*t*t))/2;y=a+(t-1)/t2*(a-last);t=t2
    corr=G.T@a;corr=corr*min(1.,.70*float(delta.norm())/(float(corr.norm())+1e-9))
    data={'rows':len(g),'math_rows':kind.count('math'),'corr_fraction':float(corr.norm()/delta.norm()),
          'linear_mean_neg_raw':float((-loss0).clamp_min(0).mean()),'linear_mean_neg_protected':float((-(G@(delta+corr))).clamp_min(0).mean())}
    models={}
    for name,dd in [('sharp',delta),('guard',delta+corr)]:
        parts=(base+dd).float().split(6656)
        vs={l:parts[i].detach()*unit[l] for i,l in enumerate(layers)}
        models[name]=vs
        Z.atomic(dict(vecs={l:v.cpu() for l,v in vs.items()},mean_norm=d['mean_norm'],args=dict(method=name,info=data)),Z.S/(name+'_'+j['short']+'.last.pt'))
    # A separate set of arithmetic prefixes for this local diagnostic; actual selection is on generated answers.
    batches=rankfit.blocks(list(range(len(valid))),lambda i:len(valid[i]['ids']),4500,rng)
    with torch.no_grad():
        for name,v in dict(base=ref,**models).items():
            data['validation_nll_'+name]=sum(float(rankfit.numloss(net,valid,ix,v))*len(ix) for ix in batches)/len(valid)
    (Z.X/f'geometry_{c}.json').write_text(json.dumps(data,indent=1))
    return data
