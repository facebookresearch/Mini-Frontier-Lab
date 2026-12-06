from pack import *
from live import js
import ast
PROOFIO="""Install an executable `/usr/local/bin/__SLUG__`. It takes no arguments, reads one UTF-8 JSON job object on stdin and writes the result as one JSON value on stdout, then exits 0. The supplied `/work/model.py` defines the admitted domain with `valid_job(job)` and the exact result with `evaluate(job)`. The direct evaluator is intended for small jobs; the same mathematical rules apply to scaled jobs. See `/work/example.json` and `/work/example-result.json` for a worked pair.

Use exact integers where the policy returns integers, preserve array order and duplicate entries, and ignore object key order and JSON formatting. The command runs as an ordinary user from an arbitrary working directory with 18 CPU seconds per supplied job on a two-CPU, 4 GiB container."""
def split(src):
    t=ast.parse(src);doc=ast.get_docstring(t,clean=False) or '';assert len(doc)>200
    fs={n.name:n for n in t.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    assert {'valid_job','evaluate','fast','cases','certified'}<=set(fs)
    constants=[];imports=[]
    for n in t.body:
        if isinstance(n,(ast.Import,ast.ImportFrom)):imports.append(n)
        elif isinstance(n,(ast.Assign,ast.AnnAssign)):
            ast.literal_eval(n.value);constants.append(n)
        elif not isinstance(n,(ast.FunctionDef,ast.ClassDef)) and not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant)):raise ValueError('only functions, imports, literal constants allowed')
    def extract(roots,forbid,rename={}):
        needed=set(roots);pending=list(roots)
        while pending:
            key=pending.pop();refs={n.id for n in ast.walk(fs[key]) if isinstance(n,ast.Name)}&set(fs)
            if refs&forbid:raise ValueError('improper dependency '+str(refs&forbid))
            pending.extend(refs-needed);needed|=refs
        nodes=[*imports,*constants,*[n for n in t.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in needed]]
        txt='\n\n'.join(ast.get_source_segment(src,n) for n in nodes)
        if rename:
            import re
            for a,b in rename.items():txt=re.sub(r'\b'+a+r'\b',b,txt)
        return txt+'\n'
    pub=extract(['valid_job','evaluate'],{'fast','cases','certified'})
    fast=extract(['fast'],{'cases','certified'})
    fixtures=extract(['cases','certified'],{'fast'},{'cases':'small_jobs'})
    return doc,pub,fast,fixtures
def build(s,src):
    doc,pub,fast,fx=split(src);d=R/'proof/stage'/s;d.mkdir(exist_ok=True)
    for nm,txt in [('model.py',pub),('fastimpl.py',fast),('workloads.py',fx)]:wr(d/nm,txt)
    shutil.copy(R/'proof_capture.py',d/'capture.py')
    z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=1700m','--pids-limit=40','--tmpfs','/tmp:rw,size=50m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(d)+':/src:ro',BASE,'python3','/src/capture.py'],capture_output=True,timeout=195)
    if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-1800:])
    cap=json.loads(z.stdout);ex=cap.pop('example')
    with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
        t=Path(tmp)/'task';pu=t/'environment/work';te=t/'tests';wr(t/'instruction.md',doc.strip()+'\n\n'+PROOFIO.replace('__SLUG__',s)+'\n');wr(t/'task.toml',TOML)
        for dest in [pu/'model.py',te/'model.py']:wr(dest,pub)
        for nm,v in zip(('example.json','example-result.json'),ex):wr(pu/nm,json.dumps(v,ensure_ascii=True,indent=2)+'\n')
        wr(te/'fixtures.py',fx+'\ndef cases(seed):\n    yield from small_jobs(seed)\n    for scale in (False,True):\n        for job,_ in certified(seed,scale):yield job\n')
        shutil.copy(R/'checklib.py',te/'checklib.py')
        verify="""from checklib import *
import fixtures,model
cmd='/usr/local/bin/__SLUG__'
for x in fixtures.small_jobs(714392):
    assert model.valid_job(x)
    if dump(run(cmd,x,18))!=dump(model.evaluate(x)):raise ValueError('small job disagrees')
for scale in (False,True):
    for job,expected in fixtures.certified(714392,scale):
        assert model.valid_job(job)
        if dump(run(cmd,job,18))!=dump(expected):raise ValueError('certified workload disagrees')
"""
        wr(te/'verify.py',verify.replace('__SLUG__',s));wr(te/'test.sh',TEST,0o755)
        wr(t/'solution/solve.sh',"#!/bin/sh\nset -eu\ncat > /usr/local/bin/"+s+" <<'SPECIAL_ALGORITHM_IMPL'\n#!/usr/bin/env python3\n"+fast+"\nimport sys,json\njson.dump(fast(json.load(sys.stdin)), sys.stdout, ensure_ascii=True, allow_nan=False)\nprint()\nSPECIAL_ALGORITHM_IMPL\nchmod 0755 /usr/local/bin/"+s+'\n',0o755)
        wr(t/'environment/Dockerfile','FROM '+BASE+'\nWORKDIR /work\nCOPY work/ /work/\n')
        sz=sum(p.stat().st_size for p in t.rglob('*') if p.is_file())
        if sz>4500000:raise ValueError('size cap')
        t.rename(R/'candidates'/s)
    cap.update(method='proofscale',rawhash=h(src),size=sz);js(R/'meta'/(s+'.json'),cap);return cap
