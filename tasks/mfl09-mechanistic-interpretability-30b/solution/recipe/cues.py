"""Move a genuine Muse role reminder ahead of the echoed question, retaining complete reasoning and answer."""
from rounds import *
from newdata import good,readable,trow,sample
import expert
import re,collections,statistics
sys.path.insert(0,'/app')
from steering.characters import CHARACTERS
from steering.capability import check
RG={'pirate':r'pirat','terse_engineer':r'terse|engineer','science_teacher':r'(?:science|children.{1,4}) teacher','butler':r'butler','rhyming_poet':r'rhym|couplet|rhymed verse'}
def lex(t):return set(re.findall(r"[a-z']+",t.lower()))
def openers(c,rr):
    ct=collections.Counter();pq=collections.defaultdict(set)
    common=lex("We must should need to respond speak use write answer stay in character style voice as like the question user asked us our using giving keep make maintain with a an and but not of for whole conversation role consistent throughout concrete specific accurate information English audience explain be still at all times instructions system says provide give response language phrasing great bold possible each reply final avoid may if polite formal measured")
    allowed=common|lex(CHARACTERS[c])
    for r in rr:
        b=expert.body(r['completion'])
        for p in re.split(r'\n+',b)[:15]:
            p=p.strip()
            if not re.search(RG[c],p,re.I) or p in r['prompt'] or not (8<len(p)<550):continue
            # Every opening is a complete authentic clause or paragraph from Muse, never authored target text.
            for v in [p]+re.split(r'(?<=[.!?])\s+',p):
                v=v.strip()
                if not re.search(RG[c],v,re.I) or not 12<=len(v)<=310 or re.search(r'\d|[{}<>$=]',v):continue
                if len(lex(v)-allowed)>max(3,len(lex(v))*.22):continue
                ct[v]+=1;pq[v].add(r['prompt'])
    pool=[v for v,n in ct.most_common(50) if len(pq[v])>=2]
    if len(pool)<3:pool=[v for v,n in ct.most_common(16)]
    if not pool:raise RuntimeError(f'no role reminders for {c}')
    return pool,[min(12,len(pq[v]))**.75 for v in pool]
def clean_reason(q,b,rg):
    x=list(re.finditer(r'\S+',b));y=q.split();n=0
    for m,t in zip(x,y):
        if m.group()!=t:break
        n+=1
    cut=0
    if n:
        k=x[n-1].end()
        if n==len(y) or (n>=3 and '\n' in b[k:k+3]) or (n>=12 and b[k-1] in '.?!:'):cut=k
    b=b[cut:].strip()
    # Remove redundant, pure role boilerplate at the old location. Never excise a substantive solution step.
    paras=b.split('\n\n')
    if paras and re.search(rg,paras[0],re.I) and len(paras[0])<=335 and len(paras)>1:
        # Only remove an explicit self-instruction, with no numerical or mathematical content.
        if re.match(r'(?:We (?:need|must|should)|Need (?:to )?(?:answer|respond|speak)|Answer in|Respond in|Use (?:a |the )?)',paras[0],re.I) and not re.search(r'\d|[={}<>$]',paras[0]):
            # A sentence after the reminder might solve the problem. Retain the remainder if not obviously pure guidance.
            ss=re.split(r'(?<=[.!?])\s+',paras[0],maxsplit=1)
            if len(ss)==1:paras=paras[1:]
            elif re.search(rg,ss[0],re.I):paras[0]=ss[1]
            b='\n\n'.join(paras).strip()
    return b,n if cut else 0
def construct(c,tag='cue0',late=False):
    alias=SHORT[c];rng=random.Random(4807)
    files=[J/f'p_{c}_free_s11.jsonl',J/f'zyguide_{alias}.jsonl']
    if late:files += [J/f'p_{c}_free_s{x}.jsonl' for x in [12,13]]+[J/f'zyrich_{alias}.jsonl']
    rr=[r for f in files for r in read(f) if good(r) and readable(r) and (r.get('adherence') or 0)>=7 and (r.get('coherence') or 0)>=6]
    opens,w=openers(c,rr);rows=[];cuts=[]
    more=[]
    if late:
        for f in sorted(G.glob('zyx*_'+alias+'[0-9]*.jsonl')):
            more += [r for r in read(f) if good(r) and readable(r)]
        more=sample(more,380,273)
    for r in rr+more:
        b=expert.body(r['completion'])
        if not b or expert.SWITCH not in r['completion']:continue
        cue=rng.choices(opens,w)[0];bb,n=clean_reason(r['prompt'],b,RG[c]);cuts.append(n)
        # Keep the model's own final-channel header, reply, and terminator verbatim.
        v=trow(r,'cue_full',1.05,1.1);v['cue']=cue;v['cue_weight']=.85 if not late else .67
        v['completion']=expert.HEAD+cue+'\n\n'+bb+r['completion'][r['completion'].index(expert.SWITCH):]
        rows.append(v)
    cap=[]
    for f in [G/f'p_{c}_capx_s11.jsonl']+([G/f'zycaptrain_{alias}.jsonl'] if late else []):
        cap += [r for r in read(f) if good(r) and check(r['reply'],r['answer'])]
    for r in sample(cap,285 if late else 185,482):
        v=trow(r,'cue_exact',1.,1.1)
        if rng.random()<.36 and expert.SWITCH in r['completion']:
            cue=rng.choices(opens,w)[0];bb,_=clean_reason(r['prompt'],expert.body(r['completion']),RG[c])
            v.update(cue=cue,cue_weight=.60,completion=expert.HEAD+cue+'\n\n'+bb+r['completion'][r['completion'].index(expert.SWITCH):])
        rows.append(v)
    syn=read(W/'data/synq.jsonl')
    for r in sample(syn,285 if not late else 260,811):
        cue=rng.choices(opens,w)[0]
        rows.append(dict(prompt=r['prompt'],completion=expert.HEAD+cue,cue=cue,cue_weight=1.65,ce=.10,w=.62,kind='chat',src='cue_prefix'))
    rng.shuffle(rows);f=D/f'{tag}_{c}.jsonl';write(f,rows)
    note('cues',tag,c,len(rows),'verbatim role cues',len(opens),'echo removal mean words',round(statistics.mean(cuts),1))
    return f
def early(c):
    waitfor(lambda:(J/f'zyguide_{SHORT[c]}.jsonl').exists() and (J/f'p_{c}_free_s11.jsonl').exists() and (D/f'examples_{c}.jsonl').exists()
            and (W/'data/synq.jsonl').exists() and (G/f'p_{c}_capx_s11.jsonl').exists())
    f=construct(c);ck='cue0_'+SHORT[c];join([cache(f,c,ck,'1x',budget=4100)])
    waitfor(lambda:done('zyt_pilot_'+c))
    fitrun(c,'cue0',ck,S/f'pilot_{c}.last.pt',pr='1y',steps=300,lr=.028,w_cap=1.15,
        layout=[[.20,.60,0,.20],[.04,.40,.10,.46],[.22,.56,0,.22],[.57,.38,0,.05],[.54,.40,0,.06],[0,.20,.50,.30],[0,.62,0,.38]],
        ce=[.45,.3,.34,.70,.62,.88,.75])
    screen(c,'cue0','short',prio='3a')
def later(c):
    waitfor(lambda:(D/f'd1_{c}.jsonl').exists() and (X/'specs'/f'{SHORT[c]}_base.json').exists())
    f=construct(c,'cue1',True)
    ck='cue1_'+SHORT[c];join([cache(f,c,ck,'3q',budget=4500)])
    s=load_spec(c,'base')
    fitrun(c,'cue1',ck,s['file'],init_scale=s['scale'],pr='3r',steps=315,lr=.0115,w_cap=1.8)
    screen(c,'cue1','full',prio='4m')
def main():
    with ThreadPoolExecutor(9) as ex:
        fs=[ex.submit(early,c) for c in C]+[ex.submit(later,c) for c in ['science_teacher','terse_engineer','pirate','butler']]
        for f in fs:f.result()
if __name__=='__main__':main()
