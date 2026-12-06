from live import *
from audit import material,footer
from profile import N
from samplefacts import facts,base
from structured import call
from sealing import duplicate_intro
from artifactmap import issues,extrarole
from lintpublic import flags
import ast,concurrent.futures as F
for dn in ('typedwork','typedready','typedmeta','typed-admit','typedpool','typed-reviews'):(R/dn).mkdir(exist_ok=True)
WRAP="""The public predicate `valid(x)` in `/work/input_contract.py` describes the admitted input profile for one {form}. The host supplies inputs in this profile; behavior outside it is unspecified. You do not need to install or run the predicate."""
def safe(s):
    t=ast.parse(s)
    if len(s)>15000 or not any(isinstance(n,ast.FunctionDef) and n.name=='valid' for n in t.body):raise ValueError('incomplete predicate')
    if any(isinstance(n,(ast.Constant,)) and n.value in (714392,19523,4171901) for n in ast.walk(t)):raise ValueError('private seed in validator')
    for n in ast.walk(t):
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            ims=[n.module or ''] if isinstance(n,ast.ImportFrom) else [k.name for k in n.names]
            if any(v.split('.')[0] not in ('re','math','collections','itertools','json','xml','string','typing','bisect','functools','operator','unicodedata','decimal','fractions','datetime') for v in ims):raise ValueError('nonstructural validator import')
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('eval','exec','open','__import__','compile'):raise ValueError('nonstructural validator call')
    return s
def run(p,m):
    z=subprocess.run(['docker','run','--rm','--read-only','--network=none','--cpus=1','--memory=1300m','--pids-limit=36','--tmpfs','/tmp:rw,size=40m','-e','METHOD='+m,'-e','PYTHONDONTWRITEBYTECODE=1','-v',str(p/'tests')+':/src:ro',base(m),'python3','/src/typecheck_run.py'],capture_output=True,timeout=110)
    if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-420:])
    return json.loads(z.stdout)
FORMS={'flowxml':'serialized XML source document','irsql':'decoded JSON request payload','irjq':'JSON input value','sed':'input text document','levels':'request including its job and pin queries','pareto':'request including its job and pin queries','printps':'decoded printer job','make':'decoded build job','proofscale':'JSON job','indexlog':'workload of initial rows and subsequent mutations/reads','windowabi':'ordered input sequence of row triples','perf':'JSON workload','sql':'database represented as table-to-row arrays'}
def one(p):
    s=p.name;m=method(s);dg=digest(p);rv=R/'typed-reviews'/s;rv.mkdir(exist_ok=True);meta=R/'typedmeta'/(s+'.json')
    try:
        work=R/'typedwork'/s
        if not work.exists():shutil.copytree(p,work)
        ft=footer(m,s);fp=facts(p);profile=read(R/'profiles'/s/(dg+'.json'),{})
        ev=f'INPUT REPRESENTATION FOR VALID: {N[m]}\n'+json.dumps(fp)[:6500]+'\nFallible prior observed discrepancies: '+json.dumps(profile.get('bad',[]))[:1500]
        # The original task is immutable. Each retry must satisfy the same original project and held-out seeds.
        for i in range(2):
            jf=rv/f'draft{i}.json';v=read(jf)
            if not v:
                v,_=call([dict(role='system',content=(R/'typed.prompt').read_text()),dict(role='user',content=ev+'\nFIXED FOOTER:\n'+ft+'\nPROJECT:\n'+material(p))],['status','ticket','predicate'],limit=6200,budget=700,temp=.18)
                js(jf,v)
            st=v['status'].strip().upper()
            if st!='WRITE':break
            src=v['predicate'].strip()
            if src.startswith('```'):src=src.split('\n',1)[1].rsplit('```',1)[0].strip()
            try:safe(src)
            except Exception as e:ev+='\nPredicate rejected: '+str(e);continue
            for dn in (work/'tests',work/'environment/work'):(dn/'input_contract.py').write_text(src+'\n')
            shutil.copy(R/'typecheck_run.py',work/'tests/typecheck_run.py')
            ticket=v['ticket'].strip().split(ft,1)[0].strip()
            if len(ticket)<130 or flags(ticket) or extrarole(ticket):ev+='\nThe previous ticket omitted useful domain content or included editorial roles.';continue
            (work/'instruction.md').write_text(ticket+'\n\n'+WRAP.format(form=FORMS[m])+'\n\n'+ft+'\n');duplicate_intro(work,m)
            chk=run(work,m);js(rv/f'run{i}.json',chk)
            if chk['bad'] or chk['wrong_type_errors'] or chk['wrong_type_accepts']:
                ev+='\nYour PREVIOUS domain validator and issue:\n'+src[:6300]+'\n'+ticket[:1850]+'\nActual rejected inputs or wrong outer types: '+json.dumps(chk)[:3400]+'. Correct the general domain rule, not just the observed records.';continue
            verify=work/'tests/verify.py';old=(p/'tests/verify.py').read_text();extra="import typecheck_run\ntypecheck_run.all_valid("+repr(m)+")\n"
            # Preserve any __future__ statements and module docstring.
            t=ast.parse(old);ls=old.splitlines(keepends=True);j=max([n.end_lineno for n in t.body if isinstance(n,ast.ImportFrom) and n.module=='__future__'] or [0]);verify.write_text(''.join(ls[:j])+extra+''.join(ls[j:]))
            qmsg="""Review the actual revised problem, especially the NEW public input predicate. It must be a generalizable user-facing profile for the intended problem, pure, sufficiently permissive for legitimate cases and consistent with every explicit prose precondition and runtime requirement. Reject a predicate that bakes in generator keys/IDs beyond the genuine schema, arbitrary sampled combinations, fabricated bounds inconsistent with the issue, excludes a natural intended case with no principled documented reason, or an admitted input that reveals a substantive reference bug. A structural guard need not solve the user's main task. Assess all actual domain, artifact and reference claims against the user's normal criterion. Return PASS or DROP and concrete evidence."""
            z=read(rv/'review.json')
            if not z:
                z,_=call([dict(role='system',content=qmsg),dict(role='user',content='Execution evidence: concrete public-input validation on all three seeds, plus unrelated-type checks:\n'+json.dumps(chk)+'\nACTUAL REVISED TASK:\n'+material(work))],['status','evidence'],limit=2000,budget=0,temp=.11,engine='q');js(rv/'review.json',z)
            ok=z['status'].strip().upper()=='PASS'
            if ok and not (R/'typedready'/s).exists():shutil.copytree(work,R/'typedready'/s)
            js(meta,dict(s=s,method=m,ok=ok,dg=digest(work),orig=dg,route='executable-input-profile',profile_n=chk['n'],profile_flags=0,edit_iteration=i,reason=z['evidence']));print('TYPED',s,ok,i,flush=True);return
        js(meta,dict(s=s,method=m,ok=False,orig=dg,reason='predicate failed capture or author judged unsuitable'))
    except Exception:(rv/'error').write_text(traceback.format_exc()[-1100:])
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(36);seen=set()
    while True:
        rows=read(R/'selection/manifest.json',{}).get('rows',[])
        order={z['s']:z for z in rows};items=[]
        for p in (R/'admitted').iterdir():
            m=method(p.name);s=p.name
            if m not in FORMS or s in seen or (R/'typedmeta'/(s+'.json')).exists() or any((R/d/s).exists() for d in ['finalpool','derivepool','sealpool','editpool','clarifypool']):continue
            area=read(R/'meta'/(s+'.json'),{});dto=order.get(s,{});items.append((m not in ('sed','make','printps','flowxml','windowabi','proofscale','indexlog','levels','pareto'),-dto.get('p',.35),-int(area.get('ir_size',0)),s,p))
        for a,b,c,s,p in sorted(items)[:max(0,57-ex._work_queue.qsize())]:
            if len(seen)>=145:break
            seen.add(s);ex.submit(one,p)
        time.sleep(9)
