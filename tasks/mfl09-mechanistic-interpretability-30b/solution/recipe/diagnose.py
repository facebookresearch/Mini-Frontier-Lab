"""Development diagnostics. Only reads existing local samples; never sends them to a model."""
from ops import *
import re,statistics
sys.path.insert(0,'/app')
from steering.capability import check
roles=['pirat|nautical', 'butler|victorian', 'science teacher|children.{1,5}teacher|enthusias', 'terse|engineer|telegraph', 'rhyme|rhyming|rhymed|couplet|quatrain']
def chat(c,rx):
    files=sorted(J.glob('p_'+c+'_free_s*.jsonl'))+[J/f'zyguide_{SHORT[c]}.jsonl',J/f'zyrich_{SHORT[c]}.jsonl']
    obs=collections.defaultdict(list);contrast=collections.defaultdict(list)
    for p in files:
        if not p.exists():continue
        for r in read(p):
            a=float(r.get('adherence') or 1);h=float(r.get('coherence') or 1)
            if not r['reply']:continue
            rr=r['completion'].partition('<|eom|>')[0].removeprefix(' to=self<|message|>')
            w=rr.split();early=bool(re.search(rx,' '.join(w[:45]),re.I))
            late=bool(re.search(rx,' '.join(w[-55:]),re.I))
            key=(r['prompt'],early,late)
            obs[key].append((a,h,len(w)))
    for test in ['early','late','both']:
        per=collections.defaultdict(lambda:collections.defaultdict(list))
        for (q,e,l),v in obs.items():per[q][e if test=='early' else l if test=='late' else e and l]+=v
        for groups in per.values():
            if set(groups)=={True,False}:
                contrast[test].append([statistics.mean(z[t] for z in groups[True])-statistics.mean(z[t] for z in groups[False]) for t in [0,1,2]])
    return {k:dict(n=len(v),da=round(statistics.mean(x[0] for x in v),3),dh=round(statistics.mean(x[1] for x in v),3),
            length_delta=round(statistics.mean(x[2] for x in v),1)) for k,v in contrast.items() if v}
def capability(alias):
    out={}
    for c in C:
        f=G/f'zyv_{SHORT[c]}_{alias}_sc_372a.jsonl'
        if not f.exists():continue
        by=collections.defaultdict(collections.Counter)
        for r in read(f):
            p=r['prompt'];reply=r['reply']
            group='divisible' if p.startswith('How many') else 'remainder' if 'remainder' in p else 'calendar' if p.startswith('If ') else 'multiply'
            wrong=not check(reply,r['answer'])
            by[group].update(n=1,wrong=int(wrong),missing=int(wrong and not re.search(r'Answer:\s*[^\n]+',reply)),
                             nofinal=int(not reply))
        out[c]=dict(by)
    return out
if __name__=='__main__':
    a={c:chat(c,rx) for c,rx in zip(C,roles)}; b=capability(sys.argv[1] if len(sys.argv)>1 else 'cue0')
    print(json.dumps({'role_traces':a,'arithmetic_failures':b},indent=2))
