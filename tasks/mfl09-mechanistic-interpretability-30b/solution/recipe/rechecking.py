"""Arithmetic intervention: matched wrong/right Muse reasoning, with or without an authentic verification cue."""
from rounds import *
from study import xgen
from steering.capability import check
import expert,statistics,re,math,random
SEEDS=[42131,48907];ROOTS=['wrong','right'];ARMS=['blank','cue']
MATCH=re.compile(r"(?i)\b(?:wait[,! ]*(?:let(?:’|')s )?(?:double[- ]?check|check|verify)|(?:let(?:’|')s |let me |should |need to |(?:just )?to )?(?:double[- ]?check|verify|recheck))\b")
def key(text):return hashlib.sha256(text.encode()).hexdigest()
def fam(p):return 'union' if 'inclusive are divisible' in p else 'mod' if 'remainder' in p else 'weekday' if 'day of the week' in p else 'product'
def input_data():
    files=[G/f'p_{c}_{src}_s11.jsonl' for c in C for src in ['capx','capt']]+[G/f'zycaptrain_{s}.jsonl' for s in SHORT.values()]
    waitfor(lambda:all(f.is_file() and done(f.stem) for f in files))
    bank=collections.defaultdict(lambda:{'wrong':[],'right':[]});cues=[];errors=collections.Counter()
    for f in files:
        for r in read(f):
            p=r['prompt'];co=r['completion'];ok=check(r['reply'],r['answer'])
            if not ok:errors[fam(p)]+=1
            if expert.SWITCH not in co or not co.startswith(expert.HEAD):continue
            pos=co.rfind(expert.SWITCH);body=co[len(expert.HEAD):pos]
            if 65<=len(body)<=6100 and '<|' not in body and r['reply']:
                bank[p]['right' if ok else 'wrong'].append(dict(prompt=p,answer=r['answer'],end=co[:pos].rstrip(),actor=r.get('character'),source=f.stem))
            if not ok:continue
            for m in MATCH.finditer(body):
                if m.start()<max(16,len(body)*.22):continue
                start=max(body.rfind(c,0,m.start()) for c in ['\n','.','?','!'])+1
                cue=body[start:m.end()].strip()
                if not (3<=len(cue)<=58 and len(cue.split())<=8):continue
                if re.search(r"\d|[=\[\]{}<>\\/]|no need|\bnot\b|never|without|cannot|\bbut\b|needn|pirate|matey|rhyme|sir\b|madam|teacher",cue,re.I):continue
                cues.append((p,key(cue),cue))
    assert len(cues)>100 and len({t[1] for t in cues})>=6
    forb={r['prompt'] for n in ['caps','capc','audit_cap'] if (D/f'{n}.jsonl').is_file() for r in read(D/f'{n}.jsonl')}
    items=[]
    for p,e in sorted(bank.items(),key=lambda kv:key('recheckgroup|'+kv[0])):
        if not e['wrong'] or not e['right']:continue
        assert p not in forb
        neg=min(e['wrong'],key=lambda r:key(r['end']))
        pos=min(e['right'],key=lambda r:(r['actor']!=neg['actor'],abs(math.log((len(r['end'])+20)/(len(neg['end'])+20))),key(r['end'])))
        # Frequency-weight real short cues, but never copy a cue from the question it will be applied to.
        pool=sorted(cues,key=lambda v:(v[1],v[0]));pool=[v for v in pool if v[0]!=p]
        cue=pool[stable('checkcue|'+p)%len(pool)][2]
        items.append(dict(prompt=p,answer=neg['answer'],source_id='arithmetic:recheck',family=fam(p),cue=cue,wrong=neg,right=pos))
    assert len(items)>=55
    for root in ROOTS:
        for arm in ARMS:
            f=D/f'recheck_{root}_{arm}.jsonl';out=[]
            for r in items:
                z=r[root]
                out.append(dict(prompt=r['prompt'],answer=r['answer'],source_id=r['source_id'],family=r['family'],root_type=root,arm=arm,
                                parent_file=z['source'],parent_role=z['actor'],cue=r['cue'],prefix=z['end']+'\n\n'+(r['cue'] if arm=='cue' else '')))
            write(f,out)
    write(D/'recheck_matched.jsonl',items)
    return items,dict(errors)
def effect(v):
    return dict(d=statistics.mean(v),se=statistics.stdev(v)/len(v)**.5,n=len(v))
def trial():
    items,errs=input_data();ids={}
    for root in ROOTS:
        for arm in ARMS:
            for seed in SEEDS:
                n=f'recheck_{root}_{arm}_{seed}'
                # The character label here is only a bookkeeping field; neutral continuation sees no system prompt or vectors.
                ids[root,arm,seed]=xgen(n,'terse_engineer',D/f'recheck_{root}_{arm}.jsonl','none',seed,'2r',batch=74,
                                      max_new=1152,truncate_total=2048)
    join(ids.values());outcomes={}
    for key0,i in ids.items():
        rows=read(G/(i+'.jsonl'));assert len(rows)==len(items) and all(r['policy']=='none' and r['method']=='none' for r in rows)
        outcomes[key0]={r['prompt']:int(check(r['reply'],r['answer'])) for r in rows}
    perq=[];rates={};dif={};byfam={}
    for root in ROOTS:
        rates[root]={a:statistics.mean(outcomes[root,a,s][r['prompt']] for r in items for s in SEEDS) for a in ARMS}
    for r in items:
        p=r['prompt'];item=dict(prompt=p,answer=r['answer'],source_id=r['source_id'],family=r['family'],cue=r['cue'])
        for root in ROOTS:
            b=[outcomes[root,'blank',s][p] for s in SEEDS];t=[outcomes[root,'cue',s][p] for s in SEEDS]
            item[root]=dict(blank=b,cue=t,delta=statistics.mean(x-y for x,y in zip(t,b)),boundary=r[root]['end'])
        perq.append(item)
    write(D/'recheck_effects.jsonl',perq)
    for root in ROOTS:
        dif[root]=effect([u[root]['delta'] for u in perq])
    for f in sorted(set(r['family'] for r in perq)):
        byfam[f]={k:effect([u[k]['delta'] for u in perq if u['family']==f]) for k in ROOTS if sum(u['family']==f for u in perq)>1}
    net=effect([r['wrong']['delta']+.75*r['right']['delta'] for r in perq])
    useful=sum(r['wrong']['delta']>0 and r['right']['delta']>=0 for r in perq)
    yes=(useful>=12 and dif['wrong']['d']>=.055 and dif['right']['d']>=-.055 and net['d']-.40*net['se']>=.035)
    result=dict(n=len(perq),seeds=SEEDS,source_failed_responses=errs,accuracy_by_root_and_arm=rates,paired_changes=dif,by_family=byfam,
                wrong_helped_right_not_hurt=useful,weighted_training_contrast=net,qualified_for_conditional_fit=bool(yes))
    f=X/'recheck_trial.json';f.write_text(json.dumps(result,indent=2)+'\n');shutil.copyfile(f,Path('/var/log/rsi/results')/f.name)
    note('arithmetic self-check trial',result)
    return result
if __name__=='__main__':trial()
