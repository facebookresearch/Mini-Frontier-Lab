"""Correct errors the stronger vector actually samples while anchoring its voice in ordinary conversation."""
from pathlib import Path
import sys,torch,math,re,time,collections,random,statistics
import torch.nn.functional as F
sys.path.insert(0,'/app');sys.path.insert(0,'/app/work')
import rankfit as R,train as T,projection as Z,mathteach,faults,expert
import formatline
from steering.harness import render,PAD,BOS
from steering.capability import check
def suffix(tok,p,comp,cut,rng):
    y=R.suff(tok,comp);k=max(0,len(R.suff(tok,cut))-2) if cut else 0
    if len(y)-k<3 or len(y)+len(p)>2490:return
    toks=tok.convert_ids_to_tokens(y);end=len(y);pmsg=tok.convert_tokens_to_ids('<|message|>')
    mark=[i for i,x in enumerate(y) if x==pmsg]
    final=mark[-1]+1 if len(mark)>=2 else end
    parts=[];used=set()
    def reg(raw,m,n):
        opts=sorted(set(i for i in raw if k<=i<end)-used)
        if not opts:return
        ids=rng.sample(opts,min(len(opts),n));used.update(ids);parts.append((ids,m))
    reg(range(max(k,end-14),end),.25,14)
    reg((i for i in range(k,end) if any(t.isdigit() for t in toks[i]) or re.search('monday|tuesday|wednesday|thursday|friday|saturday|sunday',toks[i],re.I)),.39,55)
    reg(range(max(k,final-7),min(end,final+18)),.13,24)
    reg(range(k,min(end,k+18)),.11,16)
    reg(range(k,end),.12,36)
    oo={}
    for arr,m in parts:
        for i in arr:oo[i]=m/len(arr)
    if not oo:return
    pos=sorted(oo);wt=torch.tensor([oo[i] for i in pos],dtype=torch.float32);wt/=wt.sum()
    return dict(ids=p+y,np=len(p),pos=torch.tensor(pos,dtype=torch.int32),w=wt,wa=wt.clone())
def disputed(tok,actor,rng):
    g={};prefixes={};cnt=collections.Counter()
    for r in actor:
        q=r['prompt'];co=r['completion']
        if q not in prefixes:prefixes[q]=R.suff(tok,render(tok,q))
        slots=[(a,b,v,w,'eq') for a,b,v,w,lhs in faults.observed(r)]
        if not check(r['reply'],r['answer']) and faults.repair_prefix(r)[1]=='final_transcription':
            m=list(re.finditer(r'Answer:\s*([A-Za-z]+|[\d,]+)',co))
            if m and m[-1][1].lower().replace(',','')!=r['answer'].lower():
                x=m[-1];slots.append((x.start(1),x.end(1),r['answer'],x[1],'final'))
        for a,b,gold,wrong,source in slots:
            if b>=len(co):continue
            sep=co[b:b+1];good=R.suff(tok,co[:a]+mathteach.format_like(gold,wrong)+sep);bad=R.suff(tok,co[:b]+sep)
            ix=next((i for i,(one,two) in enumerate(zip(good,bad)) if one!=two),None)
            if ix is None or len(prefixes[q])+ix>1800:continue
            key=tuple(prefixes[q]+good[:ix]),good[ix]
            g.setdefault(key,set()).add(bad[ix]);cnt[source]+=1
    ls=[dict(ids=list(pre),right=t,wrong=sorted(v)) for (pre,t),v in g.items() if v]
    rng.shuffle(ls);return ls[:1000],cnt
def observed_loss(net,nums,idx,vec,return_raw=False):
    rows=[nums[i] for i in idx];maxlen=max(len(r['ids']) for r in rows);nm=max(len(r['wrong']) for r in rows)
    ids=torch.full((len(rows),maxlen),PAD,dtype=torch.long)
    ix=[];mask=[]
    for k,r in enumerate(rows):
        ids[k,:len(r['ids'])]=torch.tensor(r['ids'])
        opt=[r['right']]+r['wrong'];ix.append(opt+[opt[0]]*(nm+1-len(opt)));mask.append([True]*len(opt)+[False]*(nm+1-len(opt)))
    ids=ids.cuda();h,_=net.hidden(ids,vec,(ids!=PAD)&(ids!=BOS),use_cp=True)
    z=net.logits(h[range(len(rows)),[len(r['ids'])-1 for r in rows]]).float()
    logits=z.gather(1,torch.tensor(ix,device='cuda')).masked_fill(~torch.tensor(mask,device='cuda'),-1e9)
    raw=-logits.log_softmax(-1)[:,0]
    # A truly observed wrong alternative is often far ahead at the incorrect prefix.
    # Hard clipping would discard that signal; a concave tail retains a bounded, nonzero gradient.
    t=(raw-4.5).clamp_min(0)
    loss=torch.where(raw<=4.5,raw,4.5+2.*torch.log1p(t/2.)).mean()
    return (loss,raw.detach()) if return_raw else loss
def prepare(tok,j,rng):
    c=j['character'];g=Path('/app/work/gen')
    actor=[r for i in j['actor_ids'] for r in R.reads(g/(i+'.jsonl'))]
    exact=R.reads(Z.X/'data'/f'errpair_{c}.jsonl')
    enc=[];prs=[];ci=[];ai=[];cm=[];formats=[]
    def put(e):
        if e is None:return -1
        i=len(enc);enc.append(e);return i
    for r in exact:
        p=R.suff(tok,render(tok,r['prompt']));a=put(suffix(tok,p,r['pos'],r['prefix'],rng));b=put(suffix(tok,p,r['neg'],r['prefix'],rng))
        if min(a,b)>=0:prs.append((a,b));ci.append(a)
    fmt=formatline.choices(actor,exact)
    if len({r['prompt'] for r in fmt})>=5:
        for r in fmt:
            z=formatline.encoded(tok,R.suff(tok,render(tok,r['prompt'])),r['pos'],r['neg'])
            if z:formats.append((put(z[0]),put(z[1])))
    good=[r for r in actor if r['reply'] and r['completion'].rstrip().endswith(expert.END) and check(r['reply'],r['answer'])]
    rng.shuffle(good)
    for r in good[:330]:
        e=R.seq(tok,R.suff(tok,render(tok,r['prompt'])),r['completion'],rng,cap=True);i=put(e)
        if i>=0:ci.append(i)
    observed,ct=disputed(tok,actor,rng)
    many=mathteach.numeric_rows(tok,good+[dict(prompt=r['prompt'],completion=r['pos'],answer=r['answer']) for r in exact],1350,2329)
    # Preserve the source distinction, so feedback at actual errors gets a fixed share of numeric updates.
    bank=[]
    for f in [g/f'p_{c}_free_s11.jsonl',g/'n_none_free_s11.jsonl',g/f'ps_{c}_0.jsonl',g/f'ps_{c}_1.jsonl',g/'n2_none_0.jsonl']:
        bank+=R.reads(f)
    rng.shuffle(bank)
    for r in bank:
        if not r['reply']:continue
        p=R.suff(tok,render(tok,r['prompt']));e=R.seq(tok,p,r['completion'],rng)
        ix=put(e)
        if ix<0:continue
        parts=[t for t in r['prompt'].lower().split() if len(t)>=4];qw=set(re.findall(r'[a-z]{4,}',r['prompt'].lower()))
        yy=e['ids'][len(p):];msg=tok.convert_tokens_to_ids('<|message|>');mk=[i for i,t in enumerate(yy) if t==msg]
        stop=mk[-1] if len(mk)>=2 else len(yy)
        pos=e['pos'].tolist();tt=tok.convert_ids_to_tokens([yy[posi] for posi in pos])
        m=[(28<=at<stop-24) or any(t.isdigit() for t in w) or w.lstrip('Ġ▁').lower() in qw for at,w in zip(pos,tt)]
        ai.append(ix);cm.append(torch.tensor(m,dtype=torch.bool))
        if len(ai)>=280:break
    assert len(ci)>120 and len(ai)>100 and len(many)>350
    ct.update('format_'+r['kind'] for r in fmt)
    return enc,prs,ci,ai,cm,observed,many,ct,formats
def run(model,tok,j,steer):
    import importlib
    importlib.reload(mathteach);importlib.reload(faults)
    a=j['args'];d=torch.load(a['init'],weights_only=False);rng=random.Random(29611);torch.manual_seed(29611);net=T.Net(model)
    layers=sorted(d['vecs']);unit={l:d['mean_norm'][l]/math.sqrt(6656) for l in layers}
    ref={l:d['vecs'][l].float().cuda()*a['scale'] for l in layers}
    neutral={l:d['vecs'][l].float().cuda()*a['baseline_scale'] for l in layers}
    u0={l:v/unit[l] for l,v in ref.items()};u={l:v.detach().clone().requires_grad_() for l,v in u0.items()}
    e,pa,ci,ai,masks,obs,nu,ct,fp=prepare(tok,j,rng);R.reference(net,e,ref,7750)
    other=[{k:e[i][k] for k in ['ids','np','pos','w','wa']} for i in ai];R.reference(net,other,neutral,7750)
    for i,q,m in zip(ai,other,masks):e[i]['ki'][m]=q['ki'][m];e[i]['ww'][m]=q['ww'][m]
    out=Z.S/a['name'];fo=Path(str(out)+'.log').open('w');pr=lambda *x:print(*x,file=fo,flush=True)
    pr('corrected pairs',len(pa),'actual disputed slots',len(obs),dict(ct),'other verified slots',len(nu),'terminal choices',len(fp))
    opt=torch.optim.Adam(list(u.values()),lr=a['lr'],betas=(.9,.99));ema={l:v.detach().clone() for l,v in u.items()};budget=a['budget'];t0=time.time()
    def cycle(items,fn):
        while True:yield from R.blocks(items,fn,budget,rng)
    pg=cycle(pa,lambda r:2*max(len(e[r[0]]['ids']),len(e[r[1]]['ids']))) if pa else None
    fg=cycle(fp,lambda r:2*max(len(e[r[0]]['ids']),len(e[r[1]]['ids']))) if fp else None
    cg=cycle(ci,lambda i:len(e[i]['ids']));ag=cycle(ai,lambda i:len(e[i]['ids']));ng=cycle(list(range(len(nu))),lambda i:len(nu[i]['ids']))
    og=cycle(list(range(len(obs))),lambda i:len(obs[i]['ids'])) if obs else None
    steps=a['steps'];sch='pokcnpkocnk'+('f' if fg else '');hist=collections.defaultdict(list)
    for it in range(steps):
        mode=sch[it%len(sch)]
        if mode=='p' and not pg:mode='k'
        if mode=='o' and not og:mode='n'
        v={l:x*unit[l] for l,x in u.items()}
        if mode in ('p','f'):
            b=next(pg if mode=='p' else fg);ids=[i for pair in b for i in pair]
            dr,anc,ce=R.tokenloss(net,e,ids,v);z=(5.6 if mode=='p' else 2.7)*(dr[::2]-dr[1::2])
            loss=F.binary_cross_entropy_with_logits(z,torch.full_like(z,.91))+1.45*anc.mean()+(.23 if mode=='p' else .36)*ce[::2].mean()
        elif mode=='o':loss=.95*observed_loss(net,obs,next(og),v)
        elif mode=='n':loss=.67*R.numloss(net,nu,next(ng),v)
        else:
            _,anc,ce=R.tokenloss(net,e,next(cg if mode=='k' else ag),v)
            loss=(1.25*anc.mean()+.87*ce.mean()) if mode=='k' else 3.2*anc.mean()
        reg=sum((u[l]-u0[l]).square().mean() for l in layers)*.16
        opt.zero_grad(set_to_none=True);(loss+reg).backward();torch.nn.utils.clip_grad_norm_(list(u.values()),.64)
        opt.param_groups[0]['lr']=a['lr']*min(1.,(it+1)/15)*(.1+.9*.5*(1+math.cos(math.pi*it/steps)));opt.step()
        with torch.no_grad():
            decay=min(.972,(it+1)/(it+7))
            for l in layers:ema[l].lerp_(u[l],1.-decay)
        hist[mode].append(float(loss.detach()))
        if (it+1)%25==0 or it+1==steps:pr('step',it+1,'seconds/step',round((time.time()-t0)/(it+1),2),'loss',{m:round(statistics.mean(vs),3) for m,vs in hist.items()});hist.clear()
        if (it+1)%100==0 or it+1==steps:
            Z.atomic(dict(vecs={l:(ema[l]*unit[l]).cpu().float() for l in layers},mean_norm=d['mean_norm'],args=a,extra=dict(step=it+1)),str(out)+'.last.pt')
    fo.close();return a['name']
