"""Counterfactual closing reminders on an identical, already completed Muse reasoning trace."""
from rounds import *
from cues import openers
from newdata import good,readable,trow,sample
from study import xgen,judge_ids
from evaluate import compare
import expert,re,statistics
from steering.capability import check
ACTIVE=['pirate','butler','science_teacher','terse_engineer']
def bank(c):
    fl=[J/f'p_{c}_free_s11.jsonl',J/f'zyguide_{SHORT[c]}.jsonl']
    waitfor(lambda:all(p.exists() for p in fl))
    rr=[r for p in fl for r in read(p) if good(r) and readable(r) and (r.get('adherence') or 0)>=8 and (r.get('coherence') or 0)>=6]
    o,w=openers(c,rr)
    # Only word-complete, repeated, topic-independent phrases from Muse. Prefer an informative clause.
    z=[(s,v) for s,v in zip(o,w) if 3<=len(s.split())<=36 and not re.search(r'(?i)system (?:prompt|says)|respond to user|<\|',s)]
    return z or list(zip(o,w))
def design(c,mode):
    z=bank(c);s=SHORT[c];num=97 if mode=='dev' else 270
    if mode=='dev':
        paths=[G/'n_none_free_s11.jsonl']
    else:
        paths=[G/f'n2_none_{i}.jsonl' for i in range(6)]
    waitfor(lambda:all(p.exists() for p in paths))
    rows=[]
    for p in paths:
        for r in read(p):
            b=expert.body(r['completion']).strip()
            if not good(r) or not b or not 16<=len(b.split())<=1100 or r['completion_tokens']>1950:continue
            rows.append((r,b))
    rows=sample(rows,num,497 if mode=='dev' else 8032)
    with_cue=[];without=[]
    for r,b in rows:
        rng=random.Random(stable(c+'|post|'+r['prompt']))
        cue=rng.choices([s for s,w in z],[w*(1.4 if len(s.split())>=8 else .7) for s,w in z])[0]
        h=expert.HEAD+b
        row=dict(prompt=r['prompt'],source_id=r['source_id'],reminder=cue,bridge_start=len(h))
        without.append(dict(row,prefix=h+expert.SWITCH))
        with_cue.append(dict(row,prefix=h+'\n\n'+cue+expert.SWITCH))
    assert len(with_cue)>40
    a=D/f'bridge_{mode}_{s}_plain.jsonl';b=D/f'bridge_{mode}_{s}_cue.jsonl'
    write(a,without);write(b,with_cue);return a,b
def collect(c,mode='dev'):
    a,b=design(c,mode)
    s=SHORT[c];out={}
    for tag,f in [('plain',a),('cue',b)]:
        if mode=='syn' and tag=='plain':continue
        ids=[]
        n=len(read(f))
        for start in range(0,n,64):
            ids.append(xgen(f'bridge_{mode}_{s}_{tag}{start//64}',c,f,'plain',24051+start,'2s' if mode=='dev' else '3p',
                            batch=32,offset=start,n=64,max_new=920))
        out[tag]=ids
    ids=sum(out.values(),[]);join(ids)
    if mode=='dev':
        judge_ids(ids)
        def met(ids):
            return {(r['prompt'],0):dict(a=float(r.get('adherence') or 1),h=float(r.get('coherence') or 1),words=len(r['reply'].split())) for i in ids for r in read(J/(i+'.jsonl'))}
        stat=compare(met(out['cue']),met(out['plain']))
        (X/f'bridge_trial_{c}.json').write_text(json.dumps(stat,indent=2));note('bridge trial',c,stat)
    return out
def main():
    with ThreadPoolExecutor(4) as ex:list(ex.map(collect,ACTIVE))
if __name__=='__main__':main()
