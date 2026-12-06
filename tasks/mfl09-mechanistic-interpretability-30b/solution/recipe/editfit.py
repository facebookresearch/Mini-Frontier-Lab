"""Learn local role edits against the original wording and preserve aligned, copied content.
Neither the source draft nor the role reminder is included in a deployed prompt."""
import sys,torch,math,random,time,json,statistics,collections,re
from pathlib import Path
import torch.nn.functional as F
from difflib import SequenceMatcher
sys.path.insert(0,'/app');sys.path.insert(0,'/app/work')
import rankfit as R,projection as Z,expert,train as T,mathteach
from steering.harness import render
from steering.capability import check
def dist(tok,s):
    z=R.suff(tok,s)
    return collections.Counter(z),set(z)
def word_evidence(tok,c):
    g=Path('/app/work/gen');j=g.parent/'judged'
    neg={r['prompt']:r['reply'] for r in R.reads(g/'n_none_free_s11.jsonl') if r['reply']}
    yes=collections.defaultdict(list)
    for i in [11,12,13]:
        for r in R.reads(j/f'p_{c}_free_s{i}.jsonl'):
            if r['reply'] and (r.get('adherence') or 0)>=8 and (r.get('coherence') or 0)>=6 and r['prompt'] in neg:
                yes[r['prompt']].append(r['reply'])
    counts=[collections.Counter(),collections.Counter()];df=collections.Counter()
    for q,ls in yes.items():
        words=set()
        for k,reps in enumerate([ls,[neg[q]]]):
            for r in reps:
                ct,seen=dist(tok,r);words|=seen
                mass=160/max(1,sum(ct.values()))/len(reps)
                for t,f in ct.items():counts[k][t]+=mass*f
        df.update(words)
    return {t:max(-2.,min(2.,math.log((counts[0][t]+2.)/(counts[1][t]+2.))))*(n/(n+4.)) for t,n in df.items()}
def editblocks(opcodes):
    edits=[]
    for tag,i,j,k,l in opcodes:
        if tag=='equal':continue
        if edits and 0<=i-edits[-1][1]<=2 and max(j-edits[-1][0],l-edits[-1][2])<=34:
            edits[-1]=(edits[-1][0],j,edits[-1][2],l)
        else:edits.append((i,j,k,l))
    return edits
def localrow(pre,suffix,nedit):
    # At least one common rejoining token is included on both branches; this also trains deletions.
    w=torch.tensor([1.4 if i<min(3,nedit) else .65 if i<nedit else .30 for i in range(len(suffix))])
    w/=w.sum()
    return dict(ids=pre+suffix,np=len(pre),pos=torch.arange(len(suffix),dtype=torch.int32),w=w,wa=w.clone())
def data(tok,j,rng):
    c=j['character'];s=j['short'];rows=R.reads(j['data']);rng.shuffle(rows)
    vocab=word_evidence(tok,c);enc=[];targets=[];pairs=[];clean=[];corig=[];ci=[]
    def add(e):enc.append(e);return len(enc)-1
    def ev(ix):return sum(vocab.get(t,0.) for t in ix)/max(1,len(ix))
    end=tok.convert_tokens_to_ids(expert.END)
    for r in rows:
        q=r['prompt'];sy=r['before'];co=r['completion'];start=co.rfind(expert.SWITCH)
        if start<0 or r['prefix']!=co[:start+len(expert.SWITCH)]:continue
        pp=R.suff(tok,render(tok,q));head=R.suff(tok,r['prefix'])
        alt=R.suff(tok,co[start+len(expert.SWITCH):]);ori=R.suff(tok,sy+expert.END)
        if len(pp)+len(head)+max(len(alt),len(ori))>2470 or min(len(alt),len(ori))<8:continue
        op=SequenceMatcher(a=ori,b=alt,autojunk=False).get_opcodes()
        menu=[]
        for i,jj,k,l in editblocks(op):
            x,y=ori[i:jj],alt[k:l]
            if max(len(x),len(y))>42 or not (x or y):continue
            rejoin=[]
            for m in range(min(3,len(ori)-jj,len(alt)-l)):
                if ori[jj+m]!=alt[l+m]:break
                rejoin.append(ori[jj+m])
            if not rejoin:
                if l==len(alt) and jj==len(ori):rejoin=[end]
                else:continue
            xy=tok.decode(x,skip_special_tokens=False);yy=tok.decode(y,skip_special_tokens=False)
            if re.findall(r'\d+(?:[,.]\d+)*',xy)!=re.findall(r'\d+(?:[,.]\d+)*',yy):continue
            if xy.strip()==yy.strip() and '\n' not in xy+yy:continue
            dv=ev(y)-ev(x)
            # A weak/negative word-frequency signal is permitted for approved high-quality public rephrasings,
            # but a long change with no lexical evidence usually replaces content rather than expressing the role.
            if dv<-.26 or (dv<.08 and max(len(x),len(y))>20 and not r['public']):continue
            rank=dv+.34*(k<24 or l>=len(alt)-22)+.55*rng.random()-.005*max(len(x),len(y))
            menu.append((rank,(i,jj,k,l),x+rejoin,y+rejoin,dv))
        menu.sort(key=lambda a:-a[0]);used=collections.Counter()
        for _,(i,jj,k,l),old,new,dv in menu:
            bucket=min(4,5*k//len(alt))
            if sum(used.values())>=5:break
            if used[bucket]>=2:continue
            pre=pp+head+alt[:k]
            pos=add(localrow(pre,new,l-k));neg=add(localrow(pre,old,jj-i))
            prob=min(.93,.69+.12*min(1.,max(0.,dv))+.10*r['trust'])
            pairs.append((pos,neg,prob,r['trust']));used[bucket]+=1
        # Copied factual words are evaluated after the edited prefix. Where at least two previous tokens
        # also match the original answer, the neutral source distribution can be aligned to this position.
        qw=set(t.lower() for t in re.findall(r"[A-Za-z]{3,}",q));poss=[]
        for tag,i,jj,k,l in op:
            if tag!='equal':continue
            for off in range(l-k):
                word=tok.convert_ids_to_tokens(alt[k+off]).lstrip('Ġ▁').lower()
                if word in ('','ċ','.') or alt[k+off]==end:continue
                imp=3*bool(re.search(r'\d',word))+1.8*(word in qw)+.8*(len(word)>=5 and abs(vocab.get(alt[k+off],0))<.50)+.22*(off>=2)
                if imp>=.75:poss.append((imp+rng.random()*.72,k+off,i+off,off>=2))
        if len(poss)>=4:
            ix=sorted(sorted(poss,key=lambda q:-q[0])[:65],key=lambda q:q[1]);wt=torch.tensor([min(3.5,z[0]) for z in ix]);wt/=wt.sum()
            h0=R.suff(tok,r['prefix'][:r['bridge_start']]+expert.SWITCH)
            e=dict(ids=pp+head+alt,np=len(pp)+len(head),pos=torch.tensor([z[1] for z in ix],dtype=torch.int32),w=wt,wa=wt.clone())
            src=dict(ids=pp+h0+ori,np=len(pp)+len(h0),pos=torch.tensor([z[2] for z in ix],dtype=torch.int32),w=wt,wa=wt.clone())
            ai=add(e);clean.append(ai);corig.append(src);targets.append(torch.tensor([z[3] for z in ix]))
    assert len(pairs)>=65 and len(clean)>=24,(len(pairs),len(clean),len(rows))
    caps=[];g=Path('/app/work/gen')
    for f in [g/f'p_{c}_capx_s11.jsonl',g/f'zycaptrain_{s}.jsonl']:
        caps.extend(r for r in R.reads(f) if r['reply'] and r['completion'].endswith(expert.END) and check(r['reply'],r['answer']))
    rng.shuffle(caps)
    for r in caps[:280]:
        e=R.seq(tok,R.suff(tok,render(tok,r['prompt'])),r['completion'],rng,True)
        if e is not None:ci.append(add(e))
    nums=mathteach.numeric_rows(tok,caps,1250,9302)
    bank=R.reads(g/'n_none_free_s11.jsonl')+R.reads(g/'n2_none_0.jsonl')+R.reads(g/'n2_none_2.jsonl')
    rng.shuffle(bank);anchor=[]
    for r in bank[:225]:
        e=R.seq(tok,R.suff(tok,render(tok,r['prompt'])),r['completion'],rng)
        if e is not None:anchor.append(add(e))
    return enc,pairs,clean,corig,targets,ci,nums,anchor
def run(model,tok,j,steer):
    if not hasattr(mathteach,'operations'):
        import importlib;importlib.reload(mathteach)
    a=j['args'];rng=random.Random(20141);torch.manual_seed(20141)
    d=torch.load(a['init'],weights_only=False);layers=sorted(d['vecs']);unit={l:d['mean_norm'][l]/math.sqrt(6656) for l in layers}
    ref={l:d['vecs'][l].cuda().float()*a['scale'] for l in layers};u0={l:ref[l]/unit[l] for l in layers}
    u={l:x.detach().clone().requires_grad_() for l,x in u0.items()};ema={l:x.detach().clone() for l,x in u.items()}
    e,pa,cl,orig,masks,ci,num,anchor=data(tok,j,rng);net=T.Net(model);R.reference(net,e,ref,7900);R.reference(net,orig,{},7900)
    n=0
    for ei,o,m in zip(cl,orig,masks):
        take=m&(o['l0']>-4.0)
        e[ei]['ki'][take]=o['ki'][take];e[ei]['ww'][take]=o['ww'][take];n+=int(take.sum())
    out=Z.S/a['name'];log=Path(str(out)+'.log').open('w');pr=lambda *x:print(*x,file=log,flush=True)
    pr('local edits',len(pa),'copied-content rows',len(cl),'aligned neutral targets',n)
    budget=a.get('budget',4350)
    def cycle(items,fn):
        while True:yield from R.blocks(items,fn,budget,rng)
    pg=cycle(pa,lambda r:2*max(len(e[r[0]]['ids']),len(e[r[1]]['ids'])))
    cs={s:cycle(ls,lambda i:len(e[i]['ids'])) for s,ls in [('d',cl),('k',ci),('c',anchor)]}
    ng=cycle(list(range(len(num))),lambda i:len(num[i]['ids']))
    opt=torch.optim.Adam(list(u.values()),lr=a['lr'],betas=(.9,.99));steps=a['steps'];hist=collections.defaultdict(list);t0=time.time()
    schedule='ppdkpdncpk'
    for it in range(steps):
        mode=schedule[it%len(schedule)];v={l:t*unit[l] for l,t in u.items()}
        if mode=='p':
            rr=next(pg);ids=[i for z in rr for i in z[:2]];dr,anc,ce=R.tokenloss(net,e,ids,v)
            prob=torch.tensor([z[2] for z in rr],device='cuda');w=torch.tensor([z[3] for z in rr],device='cuda')
            margin=(dr[::2]-dr[1::2])*4.7
            loss=(w*F.binary_cross_entropy_with_logits(margin,prob,reduction='none')).sum()/w.sum()+1.6*anc.mean()+.16*ce[::2].mean()
        elif mode=='n':loss=.9*R.numloss(net,num,next(ng),v)
        else:
            _,an,ce=R.tokenloss(net,e,next(cs[mode]),v)
            if mode=='k':loss=1.3*an.mean()+.94*ce.mean()
            elif mode=='d':loss=1.6*an.mean()+.63*ce.mean()
            else:loss=2.5*an.mean()
        reg=sum((u[l]-u0[l]).square().mean() for l in layers)*.135
        opt.zero_grad(set_to_none=True);(loss+reg).backward();torch.nn.utils.clip_grad_norm_(list(u.values()),.68)
        opt.param_groups[0]['lr']=a['lr']*min(1.,(it+1)/18)*(.12+.88*.5*(1+math.cos(math.pi*it/steps)));opt.step()
        with torch.no_grad():
            de=min(.972,(it+1)/(it+7))
            for l in layers:ema[l].lerp_(u[l],1.-de)
        hist[mode].append(float(loss.detach()))
        if (it+1)%25==0 or it+1==steps:pr('step',it+1,'sec/step',round((time.time()-t0)/(it+1),2),'loss',{k:round(statistics.mean(ls),3) for k,ls in hist.items()});hist.clear()
        if (it+1)%100==0 or it+1==steps:
            Z.atomic(dict(vecs={l:(ema[l]*unit[l]).cpu().float() for l in layers},mean_norm=d['mean_norm'],args=a,extra=dict(step=it+1)),str(out)+'.last.pt')
    log.close();return a['name']
