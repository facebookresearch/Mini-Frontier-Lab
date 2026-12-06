from ops import *
import argparse, threading, fcntl
sys.path.insert(0,'/app')
from steering.capability import check
def xgen(name,c,qs,policy='none',seed=47,prio='3e',**kw):
    return gen(name,c,qs,seed=seed,prio=prio,method='call',module='expert',policy=policy,**kw)
def judge_ids(ids,rep=1):
    # In addition to provenance checks in the base pipeline, explicitly match the public prompt text here.
    public={r['prompt'] for s in ['collect','sweep','free'] for r in read(P/f'dev_{s}.jsonl')}
    sys.path.insert(0,str(W));import judgeq
    for i in ids:
        src=G/f'{i}.jsonl'; waitfor(src.exists)
        out=J/f'{i}.jsonl'; marker=J/f'{i}.rep'
        locks=X/'judge_locks';locks.mkdir(exist_ok=True)
        with (locks/(i+'.lock')).open('a+') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            if out.exists() and marker.exists() and int(marker.read_text())>=rep:continue
            rows=read(src)
            assert rows and all(r['prompt'] in public and r.get('answer') is None for r in rows),i
            import sealed
            if sealed.confirmation_job(i):
                rows=[r for r in rows if r.get('source_id') not in sealed.ids()]
                assert len(rows)==48,i
            rr=judgeq.judge_rows(rows,repeats=rep,concurrency=48)
            write(out,rr);marker.write_text(str(rep))
            note('judge',i,rep,judgeq.summarize(rr))
def mkpool(c):
    files=[J/f'p_{c}_free_s11.jsonl']
    guide=J/f'zyguide_{SHORT[c]}.jsonl'
    if guide.exists():files.append(guide)
    rows={}
    for f in files:
        for r in read(f):
            if not r.get('reply') or not r['completion'].strip().endswith('<|eot|>'):continue
            if max(len(r['prompt']),len(r['reply']))>2050:continue
            a=float(r.get('adherence') or 1);h=float(r.get('coherence') or 1)
            if min(a,h)<6:continue
            q=r['prompt'];s=1.3*a+h-0.00012*(len(q)+len(r['reply']))
            if q not in rows or rows[q][0]<s:rows[q]=(s,dict(prompt=q,reply=r['reply'],source_id=r['source_id'],a=a,h=h))
    ex=[x[1] for x in sorted(rows.values(),key=lambda x:-x[0])[:24]]
    assert len(ex)>=5,(c,len(ex))
    write(D/f'examples_{c}.jsonl',ex)
    note('pool',c,len(ex))
def pilot():
    # guide only -> judge -> choose disjoint, high-quality examples -> two demonstrations + guide
    shutil.copy(ROOT/'expert.py',W/'expert.py')
    ids=[xgen('guide_'+SHORT[c],c,D/'free.jsonl',policy='guide',seed=11,prio='1z',batch=40) for c in C]
    join(ids);judge_ids(ids)
    for c in C:
        waitfor((J/f'p_{c}_free_s11.jsonl').exists);mkpool(c)
    ids=[xgen('rich_'+SHORT[c],c,D/'free.jsonl',policy='rich',seed=149,prio='1z',batch=20) for c in C]
    join(ids);judge_ids(ids)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cmd');ap.add_argument('ids',nargs='*');ap.add_argument('--rep',type=int,default=1);a=ap.parse_args()
    if a.cmd=='pilot':pilot()
    elif a.cmd=='judge':judge_ids(a.ids,a.rep)
    elif a.cmd=='pool':
        for c in C:mkpool(c)
