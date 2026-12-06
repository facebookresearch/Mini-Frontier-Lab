"""Cheap independent exact-file quality vote; prioritize projects without a semantic decision, never count it as a rollout."""
from live import *
from rawquality import chunks,PROMPT
from structured import call
from lintpublic import flags
from artifactmap import issues,extrarole
from audit import footer
import concurrent.futures as F
Q=R/'qstraight';Q.mkdir(exist_ok=True)
def one(p,dg):
    s=p.name;d=Q/s;d.mkdir(exist_ok=True);out=d/(dg+'.json')
    try:
        a=[]
        for part in chunks(p):
            x,_=call([dict(role='system',content=PROMPT+' Address the full actual task. Be brief; do not require the issue to duplicate exact algorithms that are expressly delegated to public code.'),dict(role='user',content=part)],['status','reason'],limit=750,budget=0,temp=.12,engine='q')
            assert x['status'].strip().upper() in ('PASS','FAIL');a.append(x)
        js(out,dict(ok=all(v['status'].strip().upper()=='PASS' for v in a),dg=dg,verdicts=a));print('QVOTE',s,[v['status'] for v in a],flush=True)
    except Exception:(d/'error').write_text(traceback.format_exc()[-620:])
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(11);seen=set()
    while True:
        priority=read(R/'selection/manifest.json',{}).get('rows',[]);sel={r['s']:r for r in priority};arr=[]
        failed=[v for f in (R/'outcomes').glob('*.json') if (v:=read(f,{})).get('category')=='unresolved' and v.get('agent_exit') in ('Submitted','LimitsExceeded','RepeatedFormatError')]
        fc={(v['slug'],v['dg']) for v in failed}
        for p in (R/'admitted').iterdir():
            s=p.name;a=read(R/'adm'/(s+'.json'),{});dg=a.get('dg','')
            if (s,dg) in seen or (Q/s/(dg+'.json')).exists():continue
            v=sel.get(s,{});z=sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
            if z>120000 and (s,dg) not in fc:continue
            g=read(R/'profiles'/s/(dg+'.json'),{});m=method(s)
            arr.append(((s,dg) not in fc,s not in sel,v.get('final',False),not (g.get('total') and not g.get('bad')),z>65000,-v.get('p',.35),s,p,dg))
        for *_,p,dg in sorted(arr)[:max(0,16-ex._work_queue.qsize())]:seen.add((p.name,dg));ex.submit(one,p,dg)
        time.sleep(9)
