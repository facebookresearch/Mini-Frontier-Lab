from pack import *
from live import js
import ast
WINIO="""Install a native SQLite loadable extension at `/work/windowstat.so` for the supplied x86-64 Linux SQLite 3.40.1 host. Loading that file with the default SQLite extension entry point must register an aggregate window function named `frame_stat` taking three SQLite INTEGER arguments. No other installation or connection setup is performed. The extension runs in an embedded application: it must provide its statistic using native code without launching other programs, loading a language interpreter, or relying on files from the development checkout. The build environment includes g++ and the SQLite extension headers.

For each ordered ROWS frame, the return value is exactly `metric(rows)` in the supplied `/work/model.py`, applied to the three-argument rows of that frame in window order, from a fresh logical start. Return the corresponding SQLite INTEGER or TEXT, including the specified value for an empty frame. Frames can grow and shrink at either end as SQLite advances the window; partitions are independent. Rows arrive in ascending order of a unique sequence number within each partition. Windows may include preceding or following rows or exclude the current row. Workloads can contain up to 105,000 rows of valid input and wide overlapping frames. A host invocation with one completed report (including input loading, execution and fetching every output) has a 12 CPU-second allowance in the two-CPU, 4 GiB environment. The extension must be readable by an ordinary user and work when the host starts in an arbitrary directory.

In `/work/example.json`, number the rows from zero: the partition is row number modulo `partitions`. `preceding_offset` and `following_offset` are signed offsets from the current position within its partition, naming inclusive lower and upper bounds; intersect that interval with the partition. `/work/example-result.json` lists the values in original row-number order."""
def parts(src):
    t=ast.parse(src);doc=ast.get_docstring(t,clean=False) or '';assert len(doc)>150
    es={}
    for n in t.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            es[n.targets[0].id]=ast.literal_eval(n.value)
    es.update({n.target.id:ast.literal_eval(n.value) for n in t.body if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name)})
    cpp=es['CPP'];assert len(cpp)>150 and 'NATIVE_WINDOW_END' not in cpp
    fs={n.name:n for n in t.body if isinstance(n,ast.FunctionDef)}
    im=[ast.get_source_segment(src,n) for n in t.body if isinstance(n,(ast.Import,ast.ImportFrom))]
    constants=[k+' = '+repr(v) for k,v in es.items() if k not in ('KIND','CPP')]
    def deps(fn,blocked):
        needed={fn};pending=[fn]
        while pending:
            f=pending.pop();ks={n.id for n in ast.walk(fs[f]) if isinstance(n,ast.Name)}&set(fs);assert blocked not in ks;pending.extend(ks-needed);needed|=ks
        return '\n'.join(im+constants+[ast.get_source_segment(src,n) for n in t.body if isinstance(n,ast.FunctionDef) and n.name in needed])+'\n'
    pub=deps('metric','cases')
    kind=es.get('KIND')
    if kind not in ('integer','text'):
        # Infer ordinary scalar metadata only; later differential checks enforce exact return types.
        z=subprocess.run(['docker','run','--rm','-i','--network=none','--read-only','--cpus=1','--memory=300m','--pids-limit=20','-e','PYTHONDONTWRITEBYTECODE=1',BASE,'python3','-I','-'],input=(pub+'\nprint(type(metric([])).__name__)\n').encode(),capture_output=True,timeout=25)
        if z.returncode:raise ValueError('invalid empty frame: '+z.stderr.decode(errors='replace')[-180:])
        kind={'int':'integer','str':'text'}[z.stdout.decode().strip()]
    return doc.strip(),cpp,kind,pub,deps('cases','metric')
def build(s,src):
    doc,cpp,kind,pub,fx=parts(src);d=R/'window/stage'/s;d.mkdir(exist_ok=True)
    impl=('#define STAT_TEXT\n' if kind=='text' else '')+(R/'window_native.frag').read_text().replace('/*__POLICY__*/',cpp)
    for nm,v in [('model.py',pub),('fixtures.py',fx),('kind',kind),('native.cpp',impl),('tree.cpp',(R/'window_tree.frag').read_text().replace('/*__POLICY__*/',cpp))]:wr(d/nm,v)
    shutil.copy(R/'windowcheck.py',d/'windowcheck.py');shutil.copy(R/'window_capture.py',d/'capture.py')
    z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=1750m','--pids-limit=56','--tmpfs','/tmp:rw,exec,mode=1777,size=320m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(d)+':/src:ro','forge-local-window','python3','/src/capture.py'],capture_output=True,timeout=480)
    if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-1900:])
    cap=json.loads(z.stdout);ex=cap.pop('example');gold=cap.pop('gold')
    with tempfile.TemporaryDirectory(dir=R/'work') as temp:
        t=Path(temp)/'task';pu=t/'environment/work';te=t/'tests';wr(t/'task.toml',TOML);wr(t/'instruction.md',doc+'\n\n'+WINIO+'\n')
        for dest in [pu,te]:wr(dest/'model.py',pub)
        for nm,v in zip(('example.json','example-result.json'),ex):wr(pu/nm,json.dumps(v,ensure_ascii=True,indent=2)+'\n')
        wr(te/'fixtures.py',fx);wr(te/'scale-digests.json',json.dumps(gold)+'\n');shutil.copy(R/'windowcheck.py',te/'windowcheck.py')
        verify="""from windowcheck import *
import model, fixtures
path='/work/windowstat.so'
for j,rows in enumerate(fixtures.cases(714392)):
    for part,lo,hi in styles(j,len(rows)):
        got,_=host(path,rows,part,lo,hi)
        exp=[model.metric(group(rows,part,i,lo,hi)) for i in range(len(rows))]
        if dump(got)!=dump(exp):raise ValueError('window result differs on small group '+str(j))
observed=[]
for j,rows in enumerate(fixtures.cases(714392,large=True)):
    for part,lo,hi in styles(j,len(rows),True):
        got,_=host(path,rows,part,lo,hi);observed.append(signature(got))
if observed!=json.loads(Path('/tests/scale-digests.json').read_text()):raise ValueError('rolling full-scale report differs')
"""
        wr(te/'verify.py',verify);wr(te/'test.sh',TEST,0o755)
        wr(t/'solution/solve.sh',"#!/bin/sh\nset -eu\ncat > /tmp/window_policy.cpp <<'NATIVE_WINDOW_END'\n"+impl.rstrip()+"\nNATIVE_WINDOW_END\ng++ -std=c++17 -O2 -shared -fPIC /tmp/window_policy.cpp -o /work/windowstat.so\nchmod 0755 /work/windowstat.so\n",0o755)
        wr(t/'environment/Dockerfile',(R/'images/window/Dockerfile').read_text()+'WORKDIR /work\nCOPY work/ /work/\n')
        sz=sum(p.stat().st_size for p in t.rglob('*') if p.is_file());assert sz<4500000
        t.rename(R/'candidates'/s)
    cap.update(method='windowabi',size=sz,kind=kind,rawhash=h(src));js(R/'meta'/(s+'.json'),cap);return cap
