"""Repair the block-24 direction where an actual same-reasoning engineer comparison lost information.
Constrain the odds of emitting omitted content and of continuing before an omitted fact; include arithmetic anchors."""
import collections,hashlib,json,math,random,re,statistics,sys
from pathlib import Path
import torch
sys.path.insert(0,'/app');sys.path.insert(0,'/app/work')
import projection as Z,rankfit as R,train as T,mathteach,expert
from steering.harness import render,EOS,PAD,BOS
from steering.capability import check
G=Path('/app/work/gen');J=Path('/app/work/judged')
WORD=re.compile(r'(?:[A-Za-z][\w#+/.-]*[\w+#]|\d+(?:[./:%-]\d+)*)')
STOP=set('there their these those while after before means because however other make makes could would should which using from with without into only some than then that this will also they them your have need just first second answer case question applies result example otherwise problem likely generally typically enough seen above below there its using used known like when doing note thus since expect check instead ensure avoids given terms really possible suggests following points thing actually actual overall usually most take want here therefore information more next must same where each does using solution another possible simply clearly making consider should especially different'.split())
LEVEL=['r4','last4']
def rr(i):return {r['prompt']:r for r in R.reads(J/(i+'.jsonl'))}
def key(q):return hashlib.sha256(q.encode()).hexdigest()
def normw(s):return s.lower().rstrip('.,;:')
def atom_matches(text):
    return [m for m in WORD.finditer(text) if len(m[0])>=4 and normw(m[0]) not in STOP or any(t.isdigit() for t in m[0])]
def boundaries(s):
    return [m.end() for m in re.finditer(r'[.!?](?=\s)|[^\s](?=\n)',s)
            if len(s[:m.end()].split())>=7 and s[m.end()-1] not in ':;,([{-' and s[:m.end()].count('```')%2==0]
def collect(tok,j):
    rng=random.Random(53813);arms={(x,y):rr(f'zyphase_{x}_to_{y}') for x in LEVEL for y in LEVEL}
    root={n:rr('zyphase_root_'+n) for n in LEVEL};qs=sorted(set.intersection(*(set(r) for r in arms.values())),key=key)
    df=collections.Counter()
    for q in qs:
        df.update({normw(m[0]) for k in arms for m in atom_matches(arms[k][q]['reply'])})
    states=[];seen=set();counts=collections.Counter();fails=set()
    def state(ids,kind,q,target=(),other=(),failure=True):
        if len(ids)>2410 or len(ids)<12:return
        item=(q,kind,len(ids),tuple(ids[-60:]),tuple(target),tuple(other))
        if item in seen:return
        seen.add(item);states.append(dict(ids=ids,kind=kind,question=q,target=list(target),other=list(other),failure=failure))
    def missing(q,src,alt,desc,whole,offset,kind,fail):
        # Real words from the more coherent reference. Prefer verifiable detail: input terms,
        # numbers, identifiers, or words distinctive of the current question.
        altatoms={normw(m[0]) for m in atom_matches(alt)};qa={normw(m[0]) for m in atom_matches(q)}
        clear={normw(m[0]) for m in atom_matches(desc)}
        terms=[];unique=set()
        for m in atom_matches(src):
            word=normw(m[0])
            if word in unique or word in altatoms:continue
            num=any(x.isdigit() for x in word)
            technical=bool(re.search(r'[_+/#]|[a-z][A-Z]',m[0]))
            if kind=='plan' and not (word in qa or word in clear or num):continue
            idf=math.log((len(qs)+2)/(df[word]+1))
            if not (num or technical or word in qa or idf>2.0):continue
            score=1.1*num+1.35*(word in qa)+.65*technical+.42*idf+.38*(word in clear)+rng.random()*.4
            unique.add(word);terms.append((score,m))
        terms=sorted(terms,key=lambda it:-it[0])[:(6 if fail else 2)]
        if not terms:return
        full=render(tok,q)+whole;start=len(render(tok,q))+offset
        obj=tok(full,add_special_tokens=False,return_offsets_mapping=True)
        ids,spans=obj['input_ids'],obj['offset_mapping']
        for _,m in terms:
            a=start+m.start();p=next((i for i,(l,e) in enumerate(spans) if l<=a<e),None)
            if p and ids[p] not in EOS:state(ids[:p],kind,q,[ids[p]],failure=fail)
        # These are naturally continued boundaries *before* a detail absent from the weaker reply.
        cuts=[k for k in boundaries(src) if any(k+3<=m.start() for _,m in terms) and k<len(src)-5]
        if cuts:
            rng.shuffle(cuts)
            for k in cuts[:(3 if fail else 1)]:
                stop=EOS if kind=='term' else [tok.convert_tokens_to_ids('<|eom|>')]
                state(R.suff(tok,render(tok,q)+whole[:offset+k]),'continue' if kind=='term' else 'reason_continue',q,stop,failure=fail)
    for q in qs:
        for start in LEVEL:
            a,b=[arms[start,fin][q] for fin in LEVEL]
            h1,h2=(a.get('coherence') or 1),(b.get('coherence') or 1)
            more=len(a['reply'].split())-len(b['reply'].split())
            if h1<6 or more<6:continue
            fail=h1>h2 and more>=8
            if fail:fails.add(q);counts['lower_quality_shortened_conditional']+=1
            if not fail and (h1<h2 or rng.random()>.55):continue
            pos=a['completion'].find(a['reply'],len(a['prefix']))
            if pos<0 or not a['reply']:continue
            missing(q,a['reply'],b['reply'],q,a['completion'],pos,'term',fail)
        hpre=[statistics.mean((arms[start,fin][q].get('coherence') or 1) for fin in LEVEL) for start in LEVEL]
        a,b=[root[n][q] for n in LEVEL];aa=expert.body(a['completion']);bb=expert.body(b['completion'])
        if hpre[0]>=6 and hpre[0]>=hpre[1] and len(aa)>80:
            fail=hpre[0]>=hpre[1]+.5
            if fail:counts['lower_quality_reasoning_root']+=1
            pos=a['completion'].find(aa);assert pos>=0
            missing(q,aa,bb,arms['r4','r4'][q]['reply'],a['completion'],pos,'plan',fail)
    cap=[]
    for r in R.reads(G/'p_terse_engineer_capx_s11.jsonl'):
        if r['reply'] and check(r['reply'],r['answer']):cap.append(r)
    # numeric_rows concatenates the entire rendered prompt and the completion prefix.
    # Recover that exact prompt, including its template boundary. Truncating the context
    # at an arbitrary token could split two states of one question across the holdout.
    bylen=collections.defaultdict(dict)
    for r in cap:
        pp=tuple(tok(render(tok,r['prompt']),add_special_tokens=False)['input_ids'])
        assert bylen[len(pp)].setdefault(pp,r['prompt'])==r['prompt']
    nums=mathteach.numeric_rows(tok,cap,190,6058);arith_prompts=set()
    for r in nums:
        ids=r['ids']
        matches=[qs[tuple(ids[:n])] for n,qs in bylen.items() if n<=len(ids) and tuple(ids[:n]) in qs]
        assert len(matches)==1,('numeric context has ambiguous or missing training prompt',len(matches))
        q='arith:'+matches[0];arith_prompts.add(q);state(ids,'arith',q,[r['right']],r['wrong'])
    counts['distinct_arithmetic_questions']=len(arith_prompts)
    counts['distinct_failed_conditional_questions']=len(fails);counts['paired_questions']=len(qs)
    return states,dict(counts)
def score(net,rows,ix,v,grad):
    rr=[rows[i] for i in ix];tl=[len(r['ids']) for r in rr]
    ids=torch.full((len(rr),max(tl)),PAD,dtype=torch.long)
    for i,r in enumerate(rr):ids[i,:tl[i]]=torch.as_tensor(r['ids'])
    ids=ids.cuda();h,_=net.hidden(ids,v,(ids!=PAD)&(ids!=BOS),use_cp=grad)
    z=net.logits(h[range(len(rr)),[l-1 for l in tl]]).float();out=[]
    for b,r in enumerate(rr):
        loc=torch.as_tensor(r['target'],device=z.device)
        if r['kind'] in ('continue','reason_continue'):
            # Higher always means better: preserve the odds of continuing at genuinely unfinished boundaries.
            out.append(z[b].index_fill(0,loc,-torch.inf).logsumexp(0)-z[b,loc].logsumexp(0))
        elif r['kind']=='arith':
            opts=loc.tolist()+r['other'];out.append(z[b,opts].log_softmax(0)[0])
        else:out.append(z[b,loc[0]]-z[b].logsumexp(0))
    return torch.stack(out)
@torch.no_grad()
def measure(net,rows,v):
    vals={}
    for ix in R.blocks(list(range(len(rows))),lambda i:len(rows[i]['ids']),4900,random.Random(9807)):
        vv=score(net,rows,ix,v,False).tolist();vals.update(zip(ix,vv))
    return [vals[i] for i in range(len(rows))]
def splitq(rows):
    out=set()
    for mathset in (False,True):
        qs=sorted({r['question'] for r in rows if (r['kind']=='arith')==mathset},key=lambda q:key('detailhold|'+q))
        out.update(qs[:max(1,round(.35*len(qs)))])
    return out
def good(r,b,y):
    if r['kind'] in ('continue','reason_continue'):return min(b,y)<7.2 and max(b,y)>-5
    if r['kind']=='arith':return min(b,y)<-.006
    return b>-8.5 and min(b,y)<-.035
def reduction(rows,base,v,held):
    out=collections.defaultdict(lambda:collections.defaultdict(list))
    for i,r in enumerate(rows):
        if r['question'] not in held:continue
        if not good(r,base[i],base[i]):continue
        out[r['kind']][r['question']].append(max(0.,base[i]-v[i]))
    return {k:dict(mean_harm=statistics.mean(statistics.mean(s) for s in by.values()),questions=len(by)) for k,by in out.items() if by}
def run(model,tok,j,steer):
    import importlib;importlib.reload(mathteach)
    import transport
    refd=torch.load(j['parent'],weights_only=False,map_location='cpu');raw0=torch.load(j['raw'],weights_only=False,map_location='cpu')
    base={l:t.float().cuda() for l,t in refd['vecs'].items()};raw={l:t.float().cuda() for l,t in raw0['vecs'].items()}
    dif=raw[24]-base[24];assert dif.norm()>0 and all(torch.equal(base[l],raw[l]) for l in (8,16))
    net=T.Net(model);rows,info=collect(tok,j);held=splitq(rows)
    a=measure(net,rows,base);b=measure(net,rows,raw)
    groups=collections.defaultdict(list);rng=random.Random(11923)
    for i,r in enumerate(rows):
        if r['question'] in held or not good(r,a[i],b[i]) or a[i]-b[i]<.018:continue
        groups[r['kind']].append(i)
    mid=(base[24]+.5*dif).detach().requires_grad_();Gm=[];rhs=[]
    for kind,n in [('term',46),('continue',35),('plan',31),('reason_continue',18),('arith',20)]:
        ix=groups[kind];rng.shuffle(ix)
        # Many questions, not dozens of constraints from the same answer. Failed pairs and larger
        # observed changes have priority within each question.
        by=collections.defaultdict(list)
        for i in ix:by[rows[i]['question']].append(i)
        for q in by:by[q].sort(key=lambda i:((not rows[i]['failure']),-(a[i]-b[i])))
        take=[];keys=list(by);rng.shuffle(keys)
        while len(take)<n and any(by.values()):
            for q in keys:
                if by[q] and len(take)<n:take.append(by[q].pop(0))
        for i in take:
            z=score(net,rows,[i],{**base,24:mid},True)
            gg,=torch.autograd.grad(z.sum(),[mid]);norm=float(gg.norm())
            if norm<2e-5 or not math.isfinite(norm):continue
            Gm.append(gg.detach()/norm)
            # Cap influence in physical vector units. Strive to undo 85% of the actual harmful change.
            rhs.append(min(.55*float(dif.norm()),.85*(a[i]-b[i])/norm))
    direction=dif;corr=torch.zeros_like(dif)
    if len(Gm)>=10:
        mat=torch.stack(Gm).double();gram=mat@mat.T;dd=torch.tensor(rhs,device='cuda',dtype=torch.float64)
        lam=.23;L=float(torch.linalg.eigvalsh(gram)[-1])+lam;alpha=torch.zeros_like(dd);yy=alpha.clone();t=1.
        for _ in range(180):
            old=alpha;alpha=(yy-(gram@yy+lam*yy-dd)/L).clamp_min(0)
            t2=(1+math.sqrt(1+4*t*t))/2;yy=alpha+(t-1)/t2*(alpha-old);t=t2
        corr=(mat.T@alpha).float()
        corr=corr*min(1.,.89*float(dif.norm())/max(1e-10,float(corr.norm())))
        direction=dif+corr
    ratio=float(direction.norm()/dif.norm())
    vv={'keep24':{**base,24:base[24]+direction},'len24':{**base,24:base[24]+ratio*dif}}
    cal=transport.split(torch.load(Z.X/'d0_eng.pt',weights_only=False))[2]
    impact=transport.held(net,cal,base,{'raw':raw,**vv})
    rv={'raw':reduction(rows,a,b,held)}
    for n,v in vv.items():
        bb=measure(net,rows,v);rv[n]=reduction(rows,a,bb,held)
        Z.atomic(dict(vecs={l:t.detach().cpu().float() for l,t in v.items()},mean_norm=refd['mean_norm'],
                      args=dict(method=n,parent=j['parent'],raw=j['raw'],norm_ratio=ratio),extra=dict(step=1)),Z.S/(n+'_eng.last.pt'))
    areas=[k for k in ('term','continue','plan','reason_continue') if k in rv['raw'] and rv['raw'][k]['questions']>=4 and rv['raw'][k]['mean_harm']>.012]
    def rel(n):
        return statistics.mean(min(2.5,rv[n][k]['mean_harm']/rv['raw'][k]['mean_harm']) for k in areas) if areas else 1.
    eligible=bool(info['distinct_failed_conditional_questions']>=10 and len(Gm)>=22 and areas and rel('keep24')<.91 and
                  impact['keep24']['reply_target_change']<=.20*min(-.015,impact['raw']['reply_target_change']) and ratio<1.18)
    report=dict(info=info,state_counts=dict(collections.Counter(r['kind'] for r in rows)),directions=len(Gm),
                held_questions=len(held),relative_update_norm=ratio,correction_over_update=float(corr.norm()/dif.norm()),
                training_holdout=rv,normalized_harm={n:rel(n) for n in rv},imitation=impact,advance_to_generation=eligible)
    (Z.X/'detail_protection.json').write_text(json.dumps(report,indent=2)+'\n')
    return {'eligible':eligible,'constraints':len(Gm),'harm':rel('keep24'),'matched_control':rel('len24')}
