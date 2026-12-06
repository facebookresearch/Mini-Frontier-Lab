from pack import *
from single import only_code
from live import js,read,digest
from optcompile import sections
import threading
VALID="""

def valid(job,plan):
    \"\"\"Check shape, inclusive integer domains, and every domain-specific feasibility rule.\"\"\"
    b=list(bounds(job))
    if type(plan) is not list or len(plan)!=len(b):return False
    if not all(type(v) is int and lo<=v<=hi for v,(lo,hi) in zip(plan,b)):return False
    return all(requirements(job,plan))
"""
OPTIO="""Install an executable at `/usr/local/bin/__SLUG__`. With no arguments it must read one UTF-8 JSON job object from stdin, print one JSON array of integers (the plan) on stdout and exit 0. Every supplied job is feasible. The supplied `/work/model.py` is the authoritative operating contract: `bounds(job)` gives the inclusive bounds in decision order, and a plan must pass `valid(job,plan)`. Among all valid plans minimize the list `objectives(job,plan)` **lexicographically**, comparing integer components from first to last. Any plan attaining the best vector is accepted. Output only the plan; objective values are used for grading, not printed by the command.

A worked job is in `/work/example.json`; `/work/example-result.json` contains one optimal plan and `/work/example-score.json` its objective vector. Solve other jobs from their data. Python 3.12 and z3-solver==5.3.2.0 are installed. Your implementation may use the public model. The command runs as an ordinary user from an arbitrary working directory with 4 GiB RAM, two CPUs and 30 CPU seconds per job."""
VERIFY="""from checklib import run
import json
import model,fixtures
from pathlib import Path
goals=json.loads(Path('/tests/scores.json').read_text())
for i,(job,score) in enumerate(zip(fixtures.cases(714392),goals,strict=True)):
    plan=run('/usr/local/bin/__SLUG__',job,30)
    if not model.valid(job,plan):raise ValueError(f'job {i}: infeasible plan')
    if list(model.objectives(job,plan))!=score:raise ValueError(f'job {i}: feasible but nonoptimal')
"""
def pack_opt(s,code):
    d=R/'algebra/stage'/s;d.mkdir(exist_ok=True)
    ticket,pub,form=sections(code);pub=pub.rstrip()+VALID
    wr(d/'authored.py',code);wr(d/'model.py',pub);wr(d/'formulation.py',form)
    shutil.copy(R/'opt_engine.py',d/'engine.py');shutil.copy(R/'opt_capture.py',d/'capture.py')
    # Some sources use __future__: annotations with standard syntax only.
    p=subprocess.run(['docker','run','--rm','--network=none','--read-only','--memory=1900m','--cpus=1','--pids-limit=36','--tmpfs','/tmp:rw,size=80m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-v',str(d)+':/src:ro','forge-opt','python3','/src/capture.py'],timeout=120,capture_output=True)
    if p.returncode:raise ValueError(p.stderr.decode(errors='replace')[-1450:])
    cap=json.loads(p.stdout);rows=cap.pop('rows')
    with tempfile.TemporaryDirectory(dir=R/'work',prefix=s+'-') as tmp:
        task=Path(tmp)/'task';env=task/'environment';tests=task/'tests';pubdir=env/'work'
        wr(pubdir/'model.py',pub);wr(tests/'model.py',pub)
        for n,o in [('example',rows[0]['p']),('example-result',rows[0]['plan']),('example-score',rows[0]['goal'])]:wr(pubdir/(n+'.json'),json.dumps(o,indent=2,ensure_ascii=False)+'\n')
        wr(tests/'fixtures.py','# Certified deployment jobs.\nimport json\n\ndef cases(seed):\n    yield from json.loads('+repr(json.dumps([r['p'] for r in rows],ensure_ascii=True,separators=(',',':')))+')\n')
        wr(tests/'scores.json',json.dumps([r['goal'] for r in rows])+'\n')
        shutil.copy(R/'checklib.py',tests/'checklib.py');wr(tests/'verify.py',VERIFY.replace('__SLUG__',s));wr(tests/'test.sh',TEST,0o755)
        lib='/usr/local/lib/'+s
        sol='#!/bin/sh\nset -eu\nmkdir -p '+lib+"\ncat > "+lib+"/engine.py <<'ENGINE_SOURCE'\n"+(d/'engine.py').read_text().rstrip()+'\nENGINE_SOURCE\ncat > '+lib+"/formulation.py <<'FORM_SOURCE'\n"+form.rstrip()+'\nFORM_SOURCE\ncat > /usr/local/bin/'+s+" <<'SOLVE_ENTRY'\n#!/usr/bin/env python3\nimport json,sys\nsys.path.insert(0,'"+lib+"')\nfrom engine import optimize\nplan,_=optimize(json.load(sys.stdin))\njson.dump(plan,sys.stdout)\nprint()\nSOLVE_ENTRY\nchmod 755 /usr/local/bin/"+s+'\n'
        wr(task/'solution/solve.sh',sol,0o755)
        wr(env/'Dockerfile',(R/'images/opt/Dockerfile').read_text()+'WORKDIR /work\nCOPY work/ /work/\n')
        wr(task/'instruction.md',ticket.strip()+'\n\n'+OPTIO.replace('__SLUG__',s)+'\n');wr(task/'task.toml',TOML)
        size=sum(p.stat().st_size for p in task.rglob('*') if p.is_file())
        if size>4700000:raise ValueError('too large')
        task.rename(R/'candidates'/s)
    cap.update(method='opt',small_agreement=len(rows),size=size,rawhash=h(code));js(R/'meta'/(s+'.json'),cap);return cap
def author_opt(it):
    s,m,idea=it;p=R/'algebra/raw'/(s+'.py');rd=R/'algebra/err'/s;rd.mkdir(exist_ok=True)
    if (R/'candidates'/s).exists():return
    (R/'ideas'/s).write_text('opt|'+idea)
    problem=''
    for attempt in range(3):
        try:
            if p.exists() and attempt==0:code=p.read_text()
            else:
                engine='d'
                prompt=(R/'opt.prompt').read_text()
                msg='Create this complete module now. Project: '+s+'\nBrief: '+idea
                if attempt>0 and p.exists():msg+='\nPrevious module:\n'+p.read_text()+'\nPacking/SMT validation failure to repair (keep complexity and feasible diverse jobs): '+problem
                code=only_code(prompt,msg,engine,False,13000,.50 if not attempt else .32);compile(code,s,'exec');p.write_text(code)
                (R/'algebra/meta'/(s+'.written')).touch()
            cap=pack_opt(s,code);print('OPT',s,cap['proven'],cap['exhaustive'],flush=True);return
        except Exception as e:
            problem=traceback.format_exc()[-1750:];(rd/f'try{attempt}').write_text(problem);print('OPTERR',s,attempt,repr(e)[:160],flush=True)
if __name__=='__main__':
    # stagger queue, skip any colliding idea previously used
    items=[tuple(l.split('|',2)) for l in (R/sys.argv[1]).read_text().splitlines() if l.strip()]
    with F.ThreadPoolExecutor(int(sys.argv[2])) as ex:list(ex.map(author_opt,items))
