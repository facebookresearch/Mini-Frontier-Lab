"""High-coverage paired specification screen: an executable promise guard plus a targeted no-rewrite consistency check."""
from live import *
from audit import footer
from samplefacts import facts
from artifactmap import issues,extrarole
from lintpublic import flags
from structured import call
import concurrent.futures as F
J=R/'fast-review';J.mkdir(exist_ok=True)
def envelope(v,maxlen):
    if len(v)<=maxlen:return v
    return v[:int(maxlen*.62)]+'\n[common/generated body excerpted for focused screening]\n'+v[-int(maxlen*.38):]
def review(p,orig):
    s=p.name;m=method(s);dg=orig['dg'];des=J/s;des.mkdir(exist_ok=True);f=des/(dg+'.json')
    try:
        instr=(p/'instruction.md').read_text();ft=footer(m,s);fp=facts(p);g=read(R/'profiles'/s/(dg+'.json'),{});cap=read(R/'meta'/(s+'.json'),{});qa=read(R/'qa'/(s+'.json'),{})
        if not g.get('total') or g.get('bad') or flags(instr) or issues(p,m,ft) or extrarole(instr):return
        doc=envelope((p/'environment/work/model.py').read_text(),14000)
        fix=envelope((p/'tests/fixtures.py').read_text(),8500)
        sol=envelope((p/'solution/solve.sh').read_text(),5400)
        verify=(p/'tests/verify.py').read_text()
        ex=next(iter(sorted((p/'environment/work').glob('example.*'))),None)
        msg='TASK:\n'+instr+'\nNORMATIVE LOCAL POLICY:\n'+doc+'\nTEST GENERATOR:\n'+fix+'\nDEPLOYMENT SOLUTION (compiler scaffolding may be excerpted):\n'+sol+'\nREAL ACCEPTANCE:\n'+verify+'\nACTUAL INPUT PROFILE:\n'+json.dumps(fp)[:5600]+'\nActual capture data: '+json.dumps(cap)[:900]
        if ex:msg+='\nSample: '+ex.read_text(errors='replace')[:1800]
        if qa:msg+='\nTwo earlier claims (fallible, inspect the actual evidence): '+str(qa.get('original_issues',''))[:1000]+'\n'+str(qa.get('issues',''))[:1000]
        pr="""Determine whether this actual Linux engineering problem is completely and correctly specified. A separate public validator checked all of its explicit numeric/shape promises against the instantiated cases; an offline reference matched the public implementation on its construction checks. Those are useful but cannot rule out false natural-language guarantees or a broken answer on other valid requests. You must compare the actual task-specific promises, the visible model, sample, generator, native/reference semantics and acceptance. An author-role directive, conflicting time budget, unspecified accepted domain, stale public docstring, impossible promised behavior or contradictory sample is a defect. Do not confuse an intended arbitrary legal answer with missing tie-breaking. Do not reject solely because some common compiler scaffolding was excerpted. Check any prior allegation, stating why two lawful alternatives cannot disagree on an observed requirement. PASS only if you can positively account for these requirements. Respond with fields status (PASS or FAIL), observation (one concrete consistency or conflict), reason (brief)."""
        v,_=call([dict(role='system',content=pr),dict(role='user',content=msg)],['status','observation','reason'],limit=1020,budget=0,temp=.10)
        st=v['status'].strip().upper();assert st in ('PASS','FAIL')
        js(f,dict(ok=st=='PASS',s=s,dg=dg,m=m,guard_n=g['total'],**v));print('FAST',s,st,flush=True)
    except Exception:(des/'error').write_text(traceback.format_exc()[-600:])
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(48);seen=set()
    while True:
        rows=read(R/'selection/manifest.json',{}).get('rows',[]);ord={q['s']:q for q in rows}
        opts=[]
        for p in (R/'admitted').iterdir():
            s=p.name;m=method(s);a=read(R/'adm'/(s+'.json'),{})
            if not a.get('ok') or (J/s/(a['dg']+'.json')).exists() or s in seen:continue
            g=read(R/'profiles'/s/(a['dg']+'.json'),{})
            if not g.get('total') or g.get('bad'):continue
            v=ord.get(s,{});opts.append((v.get('final',False),s not in ord,m not in ('flowxml','sed','make','printps','proofscale','irsql','levels','pareto','windowabi','indexlog'),-v.get('p',.3),p,a))
        for *_,p,a in sorted(opts,key=lambda r:r[:-1])[:max(0,67-ex._work_queue.qsize())]:seen.add(p.name);ex.submit(review,p,a)
        time.sleep(10)
