"""Specialized native task contract review, with exact actual counterexamples to incorrect allegations when available."""
from live import *
from authored_sources import specialist_slugs
from rawquality import chunks
from profile import profile
from artifactmap import issues,extrarole
from lintpublic import flags
from audit import footer
from structured import call
import concurrent.futures as F
NQ=R/'native-review';NQ.mkdir(exist_ok=True);NM=R/'nativemeta';NM.mkdir(exist_ok=True)
PROMPT="""Independently assess this native engineering task against its *actual public contract*. Every result the tests or reference require must be fixed by the issue, or by expressly named public code; range, ties, order, output name and dependencies must agree. Inspect the whole project, including the actual code, hidden fixture/population, public example and solve script. You will receive authentic execution evidence; it refutes a claim at most on the case it actually tests. It does not license a different false claim or guarantee correctness over an untested domain. For an alleged program bug, trace a fully specified small valid witness far enough to show the actual incorrect result, or identify a missing algebraic condition. Distinguish SQLite argument types from its return type, runtime flags from preprocessor defaults, and equality at a pinned runtime from portability to unrelated runtimes. Supply a concrete observation then status PASS or FAIL. Think independently; evidence is for checking, not a desired conclusion."""
def do_review(p,dg,eng):
    s=p.name;z=NQ/s;z.mkdir(exist_ok=True);f=z/(dg+'-'+eng+'.json')
    if f.exists():return
    cap=read(R/'meta'/(s+'.json'),{});obj=read(R/'native-objections'/(s+'.json'),{})
    ev={k:v for k,v in cap.items() if not k in ('size','rawhash','gold','examples')}
    receipt=('This native/reference capture ran inside the pinned substrate: '+json.dumps(ev)[:2000]+'.')
    if obj.get('dg')==dg:receipt+=' Additional independently executed scenario(s): '+obj['observation']+' Checks completed: '+str(obj['count'])+'.'
    try:
        vs=[]
        for part in chunks(p):
            v,_=call([dict(role='system',content=PROMPT),dict(role='user',content=receipt+'\n\n'+part)],['observation','status'],limit=4000 if eng=='d' else 1650,budget=1200 if eng=='d' else 0,temp=.13,engine=eng);assert v['status'].strip().upper() in ('PASS','FAIL');vs.append(v)
        js(f,dict(s=s,dg=dg,observations=vs,ok=all(v['status'].strip().upper()=='PASS' for v in vs),counterexample=bool(obj)));print('NATIVEREVIEW',s,eng,read(f)['ok'],flush=True)
    except Exception as e:(z/(eng+'-error')).write_text(str(e)[:450])
def worker(p,typ):
    dg=digest(p);s=p.name
    if typ=='profile':
        if (R/'profiles'/s/(dg+'.json')).exists():return
        try:profile(p,'q')
        except:traceback.print_exc()
    else:do_review(p,dg,typ)
def certify(p):
    s=p.name;m=method(s);dg=digest(p);q=read(NQ/s/(dg+'-q.json'),{});d=read(NQ/s/(dg+'-d.json'),{})
    qq=read(R/'qstraight'/s/(dg+'.json'),{});hq=read(R/'rawquality'/s/(dg+'.json'),{});g=read(R/'profiles'/s/(dg+'.json'),{});obj=read(R/'native-objections'/(s+'.json'),{})
    instr=(p/'instruction.md').read_text();path=(issues(p,m,footer(m,s)) or flags(instr) or extrarole(instr));a=read(R/'adm'/(s+'.json'),{})
    if path or not a.get('ok') or a.get('dg')!=dg or not g.get('total') or g.get('bad'):return
    if hq.get('ok') is False or q.get('ok') is False or d.get('ok') is False:return
    if qq.get('ok') is False and obj.get('dg')!=dg:return
    votes=int(q.get('ok') is True)+int(d.get('ok') is True)+int(qq.get('ok') is True)+int(hq.get('ok') is True)
    if not (q.get('ok') or d.get('ok')) or votes<2 and obj.get('dg')!=dg:return
    return dict(s=s,method=m,dg=dg,ok=True,route='native-contract-audit',reviewers=votes,input_checks=g['total'],objection_probes=obj.get('count',0),reference_controls=read(R/'meta'/(s+'.json'),{}))
if __name__=='__main__':
    seen=set();ex=F.ThreadPoolExecutor(27)
    while True:
        for s in sorted(specialist_slugs()):
            p=R/'admitted'/s
            if not p.is_dir():continue
            for typ in ('profile','q','d'):
                if (s,typ) not in seen:seen.add((s,typ));ex.submit(worker,p,typ)
            x=certify(p);f=NM/(s+'.json')
            if x:js(f,x)
            elif f.exists():f.unlink()
        time.sleep(12)
