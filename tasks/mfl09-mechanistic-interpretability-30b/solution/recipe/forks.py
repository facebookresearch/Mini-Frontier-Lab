"""Each answer branch samples the same actor at exactly the same user and reasoning prefix."""
from rounds import *
from study import xgen,judge_ids
from evaluate import compare
import expert,math,statistics
from concurrent.futures import ThreadPoolExecutor
def split(r):
    comp=r['completion']
    if expert.SWITCH in comp:
        i=comp.rfind(expert.SWITCH)+len(expert.SWITCH)
        return comp[:i]
    if comp.startswith(' to=user<|message|>'):return ' to=user<|message|>'
    return None
def genfork(c,n):
    ref='cue0' if n=='fork0' else 'base'
    waitfor(lambda:(X/'specs'/f'{SHORT[c]}_{ref}.json').exists())
    s=load_spec(c,ref)
    ids=[xgen('forkroot_'+n+'_'+SHORT[c]+str(i),c,D/'free.jsonl',seed=6239+101*i,prio='3u' if n=='fork0' else '3k',
              vec_file=s['file'],scale=s['scale'],batch=60,eval=True) for i in range(2)]
    join(ids);other=[]
    for u,ii in enumerate(ids):
        rows=[]
        for r in read(G/f'{ii}.jsonl'):
            p=split(r)
            if p and len(p)<8000:
                rows.append(dict(prompt=r['prompt'],source_id=r['source_id'],prefix=p,root=u))
        f=D/f'roots_{n}_{SHORT[c]}{u}.jsonl';write(f,rows)
        for k in range(2):
            other.append(xgen(f'forkleaf_{n}_{SHORT[c]}{u}_{k}',c,f,seed=4171+101*u+449*k,prio='3u' if n=='fork0' else '3l',
                    vec_file=s['file'],scale=s['scale'],batch=35,max_new=1600,truncate_total=2048))
    judge_ids(ids);join(other);judge_ids(other)
    tree=collections.defaultdict(dict);direct=collections.Counter()
    for u,i in enumerate(ids):
        for r in read(J/f'{i}.jsonl'):
            tree[r['prompt']][u]=dict(root=r['completion'],leaves=[])
            tree[r['prompt']][u]['leaves'].append(dict(comp=r['completion'],a=float(r.get('adherence') or 1),h=float(r.get('coherence') or 1)))
    for i in other:
        for r in read(J/f'{i}.jsonl'):
            l=tree[r['prompt']][r['root']]['leaves'];l.append(dict(comp=r['completion'],a=float(r.get('adherence') or 1),h=float(r.get('coherence') or 1)))
    rows=[dict(prompt=p,roots=[roots[u] for u in sorted(roots)]) for p,roots in tree.items()]
    a=[];h=[];na=0
    for r in rows:
        for sub in r['roots']:
            ls=sub['leaves']
            if len(ls)<2:continue
            vals=[v['a'] for v in ls]
            # Oracle measured only to quantify useful within-prefix variation. It is not an actor score.
            best=max(ls,key=lambda v:v['a']+.68*v['h']-.85*max(0.,7.-v['h']))
            a.append(best['a']-statistics.mean(vals));h.append(best['h']-statistics.mean(v['h'] for v in ls))
            na+=len(set(vals))>1
    assert len(a)>=50 and len(rows)==105,(len(a),len(rows))
    data=dict(branches=len(a),questions=len(rows),variation=na,oracle_style_gain=statistics.mean(a),oracle_coherence_gain=statistics.mean(h))
    (X/f'{n}_training_{c}.json').write_text(json.dumps(data,indent=2))
    f=D/f'tree_{n}_{c}.jsonl';write(f,rows)
    note(n,c,data);return s,f
def one(c,n):
    s,f=genfork(c,n)
    waitfor(lambda:(ROOT/'branchfit.py').is_file() and done('zycaptrain_'+SHORT[c]) and done('p_'+c+'_capt_s11'))
    shutil.copy(ROOT/'branchfit.py',W/'branchfit.py')
    name=n+'_'+SHORT[c]
    a=dict(name=name,init=s['file'],scale=s['scale'],tree=str(f),steps=325 if n=='fork' else 285,
           lr=.012 if n=='fork' else .015,budget=4600,seed=7751)
    i=job(dict(id='zyt_'+name,method='call',module='branchfit',args=a,character=c),'3m')
    join([i]);save_spec(c,n,S/(name+'.last.pt'))
    screen(c,n,'short' if n=='fork0' else 'full',prio='4f')
def main():
    if len(sys.argv)>1:ns=[(sys.argv[1],c) for c in sys.argv[2:]]
    else:ns=[('fork0',c) for c in ['science_teacher','terse_engineer']]+[('fork',c) for c in ['pirate','science_teacher','terse_engineer']]
    with ThreadPoolExecutor(len(ns)) as ex:
        fs=[ex.submit(one,c,n) for n,c in ns]
        for f in fs:f.result()
if __name__=='__main__':main()
