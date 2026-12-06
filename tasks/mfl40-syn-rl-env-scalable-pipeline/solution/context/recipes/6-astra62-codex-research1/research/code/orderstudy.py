"""Counterbalanced rerating: order of schema fields versus same-order repeat on exact tasks."""
from live import *
from qstraight import Q
from rawquality import chunks,PROMPT
from structured import call
from ruling import locate
import concurrent.futures as F,random
O=R/'field-order';O.mkdir(exist_ok=True)
def one(x):
    s,dg,control=x;out=O/s;out.mkdir(exist_ok=True);f=out/(dg+('-control' if control else '-late')+'.json')
    if f.exists():return
    try:
        p=locate(s,dg)
        if not p:return
        old=read(Q/s/(dg+'.json'),{});new=[]
        for part in chunks(p):
            v,_=call([dict(role='system',content=PROMPT+' Address the full actual task. Be brief; do not require the issue to duplicate exact algorithms that are expressly delegated to public code.'),dict(role='user',content=part)],['status','reason'] if control else ['reason','status'],limit=750,budget=0,temp=.12,engine='q')
            if v['status'].upper().strip() not in ('PASS','FAIL'):raise ValueError('nonbinary')
            new.append(v)
        js(f,dict(s=s,dg=dg,control=control,old=old['ok'],ok=all(v['status'].upper().strip()=='PASS' for v in new),actual_orders=[list(d) for d in new],verdicts=new));print('ORDER',s,control,old['ok'],read(f)['ok'],flush=True)
    except Exception as e:(out/(f.stem+'.error')).write_text(str(e)[:350])
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(11)
    rs=list(Q.glob('*/*.json'));rnd=random.Random(72041)
    cells=collections.defaultdict(list)
    for f in rs:
        o=read(f,{})
        if 'ok' not in o:continue
        p=R/'admitted'/f.parent.name;size=sum(q.stat().st_size for q in p.rglob('*') if q.is_file())
        if size>100000:continue
        cells[(method(f.parent.name),o['ok'])].append((f.parent.name,f.stem))
    for items in cells.values():rnd.shuffle(items)
    # Sample across family and original vote with predetermined order; control subset selected without seeing the second vote.
    xs=[]
    while len(xs)<105 and any(cells.values()):
        keys=list(cells);rnd.shuffle(keys)
        for k in keys:
            if cells[k] and len(xs)<105:xs.append(cells[k].pop())
    tasks=[(s,d,False) for s,d in xs]+[(s,d,True) for j,(s,d) in enumerate(xs) if j%3==1];rnd.shuffle(tasks)
    js(O/'design.json',dict(sample=tasks,original_votes=len(rs)))
    list(ex.map(one,tasks))
