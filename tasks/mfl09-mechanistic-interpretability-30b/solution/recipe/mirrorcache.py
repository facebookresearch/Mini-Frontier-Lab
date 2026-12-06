"""A KL-constrained, actor-centered style target, with corpus evidence independent of the question's subject."""
import sys,math,json,collections,hashlib
from pathlib import Path
import torch
sys.path.insert(0,'/app/work');sys.path.insert(0,'/app')
import projection as Z,train as T
from persona_heur import in_character
def read(p):return [json.loads(l) for l in Path(p).open()]
def prior(tok,c,nv):
    w=Path('/app/work');g=w/'gen';j=w/'judged';short={'pirate':'pir','butler':'but','science_teacher':'sci','terse_engineer':'eng','rhyming_poet':'poe'}[c]
    neutral={};pos=collections.defaultdict(list)
    for f in [g/'n_none_free_s11.jsonl']+sorted(g.glob('n2_none_[0-9]*.jsonl')):
        if f.exists():
            for r in read(f):
                if r['reply'] and r['completion'].rstrip().endswith('<|eot|>'):neutral[r['prompt']]=r['reply']
    for f,public in [(j/f'p_{c}_free_s{k}.jsonl',True) for k in [11,12,13]]+[(j/f'zyguide_{short}.jsonl',True),(j/f'zyrich_{short}.jsonl',True)]+[(f,False) for f in sorted(g.glob('ps2_'+c+'_[0-9]*.jsonl'))+sorted(g.glob('zyxhardq_'+short+'*.jsonl'))]:
        if not f.exists():continue
        for r in read(f):
            p=r['prompt']
            if p not in neutral or not r['reply'] or not r['completion'].rstrip().endswith('<|eot|>'):continue
            if public and ((r.get('adherence') or 1)<8 or (r.get('coherence') or 1)<6):continue
            if not public and not in_character(c,r['reply']):continue
            if len(pos[p])<4:pos[p].append(r['reply'])
    tt=[torch.zeros(nv,dtype=torch.float64) for _ in range(3)]
    for p,ls in pos.items():
        if not ls:continue
        doc=set()
        for k,rr in enumerate([ls,[neutral[p]]]):
            for t in rr:
                ids=tok(t+'<|eot|>',add_special_tokens=False)['input_ids']
                # Equal mass for equal questions, irrespective of verbosity and number of candidate positive replies.
                ct=collections.Counter(ids);ii=list(ct);zz=torch.tensor([ct[i] for i in ii],dtype=torch.float64)
                tt[k][ii]+=zz*(180/max(1,len(ids)))/len(rr);doc.update(ii)
        tt[2][list(doc)]+=1
    a,b,df=tt
    lr=((a+3.)/(b+3.)).log().clamp(-2.,2.)*(df/(df+4.))
    strength=((a-b).abs()/(a+b+8.).sqrt()/3.).tanh()*(df/(df+4.))
    toks=tok.convert_ids_to_tokens(list(range(nv)))
    num=torch.tensor([any(k.isdigit() for k in (t or '')) for t in toks],dtype=torch.bool)
    return lr.float().cuda(),strength.float().cuda(),num.cuda(),len(pos)
@torch.no_grad()
def run(model,tok,j,steer):
    c=j['character'];d=torch.load(j['init'],weights_only=False);ref={l:v.cuda().float()*j['scale'] for l,v in d['vecs'].items()}
    rr=read(j['data']);enc=Z.encode(tok,rr,c,2450,'guide',117)
    net=T.Net(model);lg,rel,num,nq=prior(tok,c,model.lm_head.weight.shape[0])
    total=0;skl=0.;nt=0
    ident=hashlib.sha256(Path(j['init']).read_bytes()).hexdigest()+':'+str(float(j['scale']))
    for ix in Z.batches(enc,5100,'pt'):
        ht=Z.chosen_hidden(net,enc,ix,'pt',{});hn=Z.chosen_hidden(net,enc,ix,'ids',{});hb=Z.chosen_hidden(net,enc,ix,'ids',ref)
        seg=torch.cat([enc[i]['seg'] for i in ix]).cuda();ls=collections.defaultdict(list)
        for a in range(0,len(ht),96):
            t=net.logits(ht[a:a+96]).float().log_softmax(-1);n=net.logits(hn[a:a+96]).float().log_softmax(-1)
            b=net.logits(hb[a:a+96]).float().log_softmax(-1);pb=b.exp();dd=(t-n).clamp(-2.5,2.5)
            sg=seg[a:a+96];reply=(sg==3)|(sg==4)
            # Contextual style evidence is trusted most when the same token changes consistently across unrelated questions.
            agree=(dd*lg[None,:])>0
            lexical=dd*(.55+.45*rel[None,:]*agree)+.22*lg[None,:]
            lexical[:,num]*=.16
            reward=torch.where(reply[:,None],lexical,dd*.70)
            mean=(pb*reward).sum(-1,keepdim=True)
            var=(pb*(reward-mean).square()).sum(-1,keepdim=True)
            alpha=(.28/(var+.006)).sqrt().clamp(max=1.3)
            guided=(b+alpha*reward).log_softmax(-1)
            if reply.any():
                skl+=float((guided.exp()*(guided-b)).sum(-1)[reply].sum());nt+=int(reply.sum())
            for key,z,k in [('g',guided,64),('t',t,64),('n',n,64),('b',b,48)]:
                it,wt=Z.top(z,k);ls[key+'i'].append(it);ls['np2' if key=='n' else key+'p'].append(wt)
        size=[len(enc[i]['pos']) for i in ix]
        for key,v in ls.items():
            for i,z in zip(ix,torch.cat(v).split(size)):enc[i][key]=z.clone()
        total+=len(seg)
    for e in enc:del e['pt'];e['actor_id']=ident
    Z.atomic(enc,Z.X/(j['cache']+'.pt'))
    res=dict(rows=len(enc),positions=total,reply_target_kl=skl/max(1,nt),matched_prior_questions=nq,
             reliable_vocab=int((rel>.35).sum()))
    (Z.X/f'mirror_{c}.json').write_text(json.dumps(res))
    return res
