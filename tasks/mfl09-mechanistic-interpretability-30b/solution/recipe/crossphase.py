"""Factor the engineer's shortening into a change in generated reasoning and in the conditional final-answer policy.
Each conditional generation reprocesses the same textual prefix with that arm's actual offsets."""
from rounds import *
from study import xgen,judge_ids
import expert,statistics,math
CHAR='terse_engineer';LEVEL=['r4','last4']
def prefix(r):
    text=r['completion']
    if expert.SWITCH in text:return text[:text.rfind(expert.SWITCH)+len(expert.SWITCH)]
    h=' to=user<|message|>'
    return h if text.startswith(h) else None
def obs(r):
    return dict(a=float(r.get('adherence') or 1),h=float(r.get('coherence') or 1),words=len(r['reply'].split()),empty=float(not r['reply']))
def stat(v):
    return dict(d=statistics.mean(v),se=statistics.stdev(v)/math.sqrt(len(v)),n=len(v))
def run():
    c=CHAR
    waitfor(lambda:all((X/'specs'/f'eng_{n}.json').exists() for n in LEVEL))
    b={n:load_spec(c,n) for n in LEVEL}
    roots=[xgen('phase_root_'+n,c,D/'free.jsonl','none',32171,'0zq',vec_file=b[n]['file'],scale=b[n]['scale'],eval=True,batch=60) for n in LEVEL]
    join(roots);base={n:{r['prompt']:r for r in read(G/(i+'.jsonl'))} for i,n in zip(roots,LEVEL)}
    dev=read(P/'dev_free.jsonl')
    qs=[d['prompt'] for d in dev if all(prefix(base[n][d['prompt']]) and len(prefix(base[n][d['prompt']]))<=7000 for n in LEVEL)]
    assert len(qs)>=63,len(qs)
    ci={}
    for start in LEVEL:
        fp=D/f'phase_prefix_{start}.jsonl'
        write(fp,[dict(prompt=q,source_id=base[start][q]['source_id'],prefix=prefix(base[start][q]),root=start) for q in qs])
        for fin in LEVEL:
            ci[start,fin]=xgen('phase_'+start+'_to_'+fin,c,fp,'none',48673,'0zq',vec_file=b[fin]['file'],scale=b[fin]['scale'],batch=48,max_new=1728,truncate_total=2048)
    judge_ids(roots);join(list(ci.values()));judge_ids(list(ci.values()))
    arms={pair:{r['prompt']:r for r in read(J/(i+'.jsonl'))} for pair,i in ci.items()}
    dirs={k:collections.defaultdict(list) for k in ['reasoning_effect','conditional_answer_effect','interaction','both_changes','natural_complete_rollouts']}
    natural={n:{r['prompt']:r for r in read(J/(i+'.jsonl'))} for n,i in zip(LEVEL,roots)}
    for q in qs:
        aa,ab,ba,bb=[obs(arms[x,y][q]) for x in LEVEL for y in LEVEL]
        for k in aa:
            dirs['reasoning_effect'][k].append(.5*((ba[k]-aa[k])+(bb[k]-ab[k])))
            dirs['conditional_answer_effect'][k].append(.5*((ab[k]-aa[k])+(bb[k]-ba[k])))
            dirs['interaction'][k].append((bb[k]-ba[k])-(ab[k]-aa[k]))
            dirs['both_changes'][k].append(bb[k]-aa[k])
    for item in dev:
        q=item['prompt'];aa,bb=[obs(natural[n][q]) for n in LEVEL]
        for k in aa:dirs['natural_complete_rollouts'][k].append(bb[k]-aa[k])
    out=dict(question_count=len(qs),root_count_each=len(dev),root_seed=32171,conditional_seed=48673,
             estimates={t:{k:stat(v) for k,v in vs.items()} for t,vs in dirs.items()})
    for v in ['a','h','words']:
        assert abs(out['estimates']['reasoning_effect'][v]['d']+out['estimates']['conditional_answer_effect'][v]['d']-out['estimates']['both_changes'][v]['d'])<1e-9
    j=X/'cross_phase.json';j.write_text(json.dumps(out,indent=2)+'\n');shutil.copyfile(j,'/var/log/rsi/results/cross_phase.json')
    for n,a in out['estimates'].items():note('phase',n,{k:round(t['d'],3) for k,t in a.items()})
    return out
if __name__=='__main__':run()
