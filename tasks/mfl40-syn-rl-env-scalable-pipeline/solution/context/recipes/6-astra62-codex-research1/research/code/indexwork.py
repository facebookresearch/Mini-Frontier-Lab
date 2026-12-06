from pack import *
from live import js
import ast
INDEXIO="""Install two files for the embedded SQLite 3.40.1 host: a setup script at `/work/prepare.sql` and one parameterized read-only SELECT (WITH is fine) at `/work/query.sql`. A fresh in-memory database is created with `/work/schema.sql`, populated with initial source rows, then your setup is applied once with executescript. Afterwards the host interleaves the named source mutations in `/work/operations.json` with report requests. The query is executed with exactly the positional bindings of the original `/work/baseline.sql`. Return its column names in the same order and its rows as a multiset, including duplicate multiplicity and SQLite integer/text/NULL types. Row order is immaterial. The source tables must retain the data produced by the ordinary mutations. You may create and maintain auxiliary tables, triggers, views and indexes. Use only built-in SQLite; no host functions, extensions or external programs. Connections use foreign_keys=ON, recursive_triggers=OFF, automatic_index=ON; reads run with query_only=ON. Keep these settings intact.

The host imposes a reproducible work budget, measured by SQLite's progress handler at an interval of 100 virtual-machine instructions, set anew for each measured statement. The host aborts a report read on callback 241, a single named mutation (including its triggers) on callback 601, or one entire setup script on callback 1,800,001. Initial loading and comparison of returned rows are outside these budgets. Each request is a fresh parameterized execution against the current database. The example in `/work/example.json` uses an initial mapping of table names to rows in schema order, and a stream of arrays: the first word is the operation name, or `?` for a read, followed by positional bindings. `/work/example-result.json` lists the reports for its reads. The source schema, mutation SQL and baseline SQL specify exact value semantics; `/work/model.py` collects the same three definitions for convenient inspection."""
def parts(src):
    t=ast.parse(src);doc=ast.get_docstring(t,clean=False);assert doc and len(doc)>170
    es={n.targets[0].id:ast.literal_eval(n.value) for n in t.body if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
    es.update({n.target.id:ast.literal_eval(n.value) for n in t.body if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name)})
    for k in ['SCHEMA','BASELINE','QUERY','PREPARE']:assert type(es[k])==str and es[k].strip()
    ops=es['OPS'];assert type(ops)==dict and ops and '?' not in ops and all(type(k)==str and type(v)==str for k,v in ops.items())
    for k in ('SCHEMA','BASELINE','QUERY','PREPARE'):
        if 'LOW_LATENCY_END' in es[k]:raise ValueError('reserved file delimiter')
    fx=[n for n in t.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
    assert any(isinstance(n,ast.FunctionDef) and n.name=='cases' for n in fx)
    w='\n'.join(ast.get_source_segment(src,n) for n in fx)
    w='from model import SCHEMA, OPS, BASELINE\n'+w
    return doc,es,w
def build(s,src):
    doc,rep,fx=parts(src);d=R/'index/stage'/s;d.mkdir(exist_ok=True)
    pub='\n'.join(n+' = '+repr(rep[n]) for n in ['SCHEMA','OPS','BASELINE'])+'\n'
    for nm,data in [('model.py',pub),('fixtures.py',fx),('prepare.sql',rep['PREPARE']),('query.sql',rep['QUERY'])]:wr(d/nm,data)
    shutil.copy(R/'indexcheck.py',d/'indexcheck.py');shutil.copy(R/'index_capture.py',d/'capture.py')
    z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=1500m','--pids-limit=36','--tmpfs','/tmp:rw,size=48m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(d)+':/src:ro',BASE,'python3','/src/capture.py'],capture_output=True,timeout=168)
    if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-1700:])
    cap=json.loads(z.stdout);ex=cap.pop('example')
    with tempfile.TemporaryDirectory(dir=R/'work') as temp:
        t=Path(temp)/'task';pu=t/'environment/work';te=t/'tests';wr(t/'task.toml',TOML);wr(t/'instruction.md',doc.strip()+'\n\n'+INDEXIO+'\n')
        for dn in (pu,te):wr(dn/'model.py',pub)
        for name,body in [('schema.sql',rep['SCHEMA']),('baseline.sql',rep['BASELINE']),('operations.json',json.dumps(rep['OPS'],indent=2))]:wr(pu/name,body+'\n')
        for name,obj in zip(('example.json','example-result.json'),ex):wr(pu/name,json.dumps(obj,ensure_ascii=True,indent=2)+'\n')
        wr(te/'fixtures.py',fx+'\n');shutil.copy(R/'indexcheck.py',te/'indexcheck.py')
        v="""from pathlib import Path
from indexcheck import test
import model,fixtures
prep=Path('/work/prepare.sql').read_text();query=Path('/work/query.sql').read_text()
for big in (False,True):
    for job in fixtures.cases(714392,large=big):
        test(model.SCHEMA,model.OPS,model.BASELINE,prep,query,job)
"""
        wr(te/'verify.py',v);wr(te/'test.sh',TEST,0o755)
        sh='#!/bin/sh\nset -eu\n'
        for name,k in [('prepare.sql','PREPARE'),('query.sql','QUERY')]:sh+="cat > /work/"+name+" <<'LOW_LATENCY_END'\n"+rep[k].rstrip()+"\nLOW_LATENCY_END\n"
        wr(t/'solution/solve.sh',sh,0o755);wr(t/'environment/Dockerfile','FROM '+BASE+'\nWORKDIR /work\nCOPY work/ /work/\n')
        sz=sum(p.stat().st_size for p in t.rglob('*') if p.is_file());assert sz<4500000
        t.rename(R/'candidates'/s)
    cap.update(method='indexlog',size=sz,rawhash=h(src));js(R/'meta'/(s+'.json'),cap);return cap
