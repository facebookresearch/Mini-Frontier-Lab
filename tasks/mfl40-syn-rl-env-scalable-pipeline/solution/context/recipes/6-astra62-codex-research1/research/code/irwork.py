from pack import *
from ircompiler import sql,jq
from irext import patch
from threading import Lock
_extract=patch(); _ir_lock=Lock()
def extract(code):
    with _ir_lock:return _extract(code)
from single import only_code
from cleanfiles import python as strip_source
from live import js,method
import random
IRSQL="""Deliver a self-contained SQLite 3.40.1 script at `/work/report.sql` that installs a live view `report(id, result)` over `requests(id INTEGER PRIMARY KEY, payload TEXT NOT NULL)`. Each payload is one JSON job document. The host applies the script to the empty schema, then inserts documents and may delete or replace rows. The view must return exactly one row per current request, with the same integer id and the result as **JSON text**, including JSON quoting for a scalar string. Report row order does not matter. Use SQLite builtins (including JSON1); helper views are allowed, no external executables, extensions or UDFs.

The normative transform on one decoded document is `evaluate(job)` in the supplied `/work/model.py`. Match its JSON value: array order, types and integer values matter; object key order and formatting do not. `/work/example.json` is one decoded input payload and `/work/example-result.json` is its expected decoded report value."""
from packx import FOOT
IRJQ=FOOT['jq']
def buildir(s,m,code):
    d=R/'transpile/stage'/s;d.mkdir(exist_ok=True)
    title,pub,comp=extract(code);program=(sql if m=='irsql' else jq)(comp)
    wr(d/'authored.py',code);wr(d/'model.py',pub);wr(d/'program',program)
    shutil.copy(R/'ircheck.py',d/'ircheck.py');shutil.copy(R/'ir_capture.py',d/'capture.py')
    base=BASE if m=='irsql' else 'forge-local-jq'
    proc=subprocess.run(['docker','run','--rm','--network=none','--read-only','--memory=1600m','--cpus=1','--pids-limit=48','--tmpfs','/tmp:rw,size=64m','-e','METHOD='+m,'-e','PYTHONDONTWRITEBYTECODE=1','-v',str(d)+':/src:ro',base,'python3','/src/capture.py'],capture_output=True,timeout=90)
    if proc.returncode:raise ValueError(proc.stderr.decode(errors='replace')[-1400:])
    cap=json.loads(proc.stdout);sample=cap.pop('example');ticket=title.strip()+'\n\n'+(IRSQL if m=='irsql' else IRJQ)+'\n'
    with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
        task=Path(tmp)/'task';pubdir=task/'environment/work';test=task/'tests'
        wr(pubdir/'model.py',pub);wr(test/'model.py',pub)
        # Isolate the fixture factory and explicit stdlib imports, leaving the public model authoritative.
        import ast
        tree=ast.parse(code);case=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cases')
        fixture='from model import *\n'+'\n'.join('from model import '+n.name for n in ast.parse(pub).body if isinstance(n,ast.FunctionDef) and n.name.startswith('_'))+'\n'+'\n'.join(ast.unparse(n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)) and '__future__' not in ast.unparse(n))+'\n'+ast.get_source_segment(code,case)+'\n'
        wr(test/'fixtures.py',fixture)
        for name,v in zip(['example.json','example-result.json'],sample):wr(pubdir/name,json.dumps(v,indent=2,ensure_ascii=False)+'\n')
        path='/work/report.sql' if m=='irsql' else '/work/filter.jq'
        if m=='irsql':wr(pubdir/'schema.sql','CREATE TABLE requests(id INTEGER PRIMARY KEY, payload TEXT NOT NULL);\n')
        wr(task/'solution/solve.sh',"#!/bin/sh\nset -eu\ncat > "+path+" <<'FORGE_CODE_EOF'\n"+program.rstrip()+"\nFORGE_CODE_EOF\n",0o755)
        shutil.copy(R/'ircheck.py',test/'ircheck.py');wr(test/'verify.py',"from ircheck import exercise\nimport model,fixtures\nexercise("+repr(m)+","+repr(path)+",list(fixtures.cases(714392)),model)\n");wr(test/'test.sh',TEST,0o755)
        docker='FROM '+BASE+'\n' if m=='irsql' else (R/'images/jq/Dockerfile').read_text()
        wr(task/'environment/Dockerfile',docker+'WORKDIR /work\nCOPY work/ /work/\n');wr(task/'instruction.md',ticket);wr(task/'task.toml',TOML)
        size=sum(p.stat().st_size for p in task.rglob('*') if p.is_file())
        if size>4500000:raise ValueError('oversize')
        task.rename(R/'candidates'/s)
    cap.update(method=m,ir_size=len(comp.i),size=size,rawhash=h(code));js(R/'meta'/(s+'.json'),cap);return cap
def one(it):
    s,m,idea=it;p=R/'transpile/raw'/(s+'.py');d=R/'transpile/err'/s;d.mkdir(exist_ok=True)
    if (R/'candidates'/s).exists():return
    (R/'ideas'/s).write_text(m+'|'+idea);problem=''
    for a in range(4):
        try:
            if a==0 and p.exists():code=p.read_text()
            else:
                msg='Author this complete Python module. Project '+s+'. Engineering brief:\n'+idea
                if p.exists():msg+='\nPrior version, please correct it (retain mechanism):\n'+p.read_text()+'\nCompiler/differential failure: '+problem
                code=only_code((R/'ir.prompt').read_text(),msg,'d',False,11500,.52 if not a else .28)
                code=strip_source(code,'evaluate');compile(code,s,'exec');p.write_text(code)
            cap=buildir(s,m,code);print('IR',s,cap,flush=True);return
        except Exception as e:
            problem=repr(e)[:2100];wr(d/f'try{a}',traceback.format_exc()[-2600:]);print('IRERR',s,a,problem[:145],flush=True)
if __name__=='__main__':
    seen=set();ex=F.ThreadPoolExecutor(int(sys.argv[2]))
    while True:
        items=[tuple(l.split('|',2)) for l in (R/sys.argv[1]).read_text().splitlines() if l.strip()]
        for it in items:
            if it[0] not in seen:seen.add(it[0]);ex.submit(one,it)
        if (R/'ctl'/'stop-ir-gen').exists():break
        time.sleep(2)
    ex.shutdown()
