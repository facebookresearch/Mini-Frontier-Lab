from pack import *
from flowlang import unpack
from pressnorm import normalize
from psbackend import program
from live import js
PRESSIO="""Implement the printer procedure `layoutJob` in a self-contained PostScript Level 3 file at `/work/layout.ps`. Loading this file defines the procedure; calling it consumes one job dictionary from the operand stack and leaves exactly one display-list array. The preflight spooler uses Ghostscript 10.0.0 in safer mode without a display device; no external resources or helper processes are available. Each supplied job is allowed 13 CPU seconds. Job dictionaries have ASCII keys (PostScript string keys, equivalent to the corresponding literal names), JSON strings are PostScript strings, and arrays, integers and booleans retain their types.

The normative geometric policy is `evaluate(job)` in `/work/model.py`. Job and result coordinates are integer points with x increasing right and y up. Marks are arrays with a string opcode, in the exact order returned by the policy: `["box", gray, x0, y0, x1, y1]`, `["disc", gray, cx, cy, radius]`, `["stroke", gray, width, [[x,y],...]]`, or `["fill", gray, [[x,y],...]]`. Gray is an integer from 0 (black) to 255 (white). The consumer inspects individual marks as well as drawing them: match opcode, operand types, integer coordinates, vertex order and grouping exactly. See `/work/example.json` and `/work/example-result.json` for one decoded job and display list."""
def build(s,src):
    return package(s,src,*unpack(src,normalize),'flow')
def build_py(s,src):
    from irwork import extract
    import ast
    doc,pub,comp=extract(src);t=ast.parse(src);c=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='cases')
    fixtures='from model import *\n'+'\n'.join('from model import '+n.name for n in ast.parse(pub).body if isinstance(n,ast.FunctionDef) and n.name.startswith('_'))+'\n'+ast.get_source_segment(src,c)+'\n'
    return package(s,src,doc,pub,comp,fixtures,'python')
def package(s,src,doc,pub,comp,fixtures,variant):
    d=R/'press/stage'/s;d.mkdir(exist_ok=True);prog=program(comp)
    for name,body in [('model.py',pub),('layout.ps',prog),('fixtures.py',fixtures)]:wr(d/name,body)
    shutil.copy(R/'presscheck.py',d/'presscheck.py');shutil.copy(R/'press_capture.py',d/'capture.py')
    z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=800m','--pids-limit=32','--tmpfs','/tmp:rw,size=50m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(d)+':/src:ro','forge-local-press','python3','/src/capture.py'],capture_output=True,timeout=150)
    if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-1500:])
    cap=json.loads(z.stdout);ex=cap.pop('example')
    with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
        t=Path(tmp)/'task';pu=t/'environment/work';te=t/'tests'
        wr(t/'instruction.md',doc+'\n\n'+PRESSIO+'\n');wr(t/'task.toml',TOML)
        for dst in [pu/'model.py',te/'model.py']:wr(dst,pub)
        for nm,v in zip(('example.json','example-result.json'),ex):wr(pu/nm,json.dumps(v,indent=2,ensure_ascii=True)+'\n')
        wr(te/'fixtures.py',fixtures);shutil.copy(R/'presscheck.py',te/'presscheck.py')
        wr(te/'verify.py',"import presscheck,model,fixtures\nfor i,x in enumerate(fixtures.cases(714392)):\n    presscheck.check('/work/layout.ps',x,model.evaluate(x))\n");wr(te/'test.sh',TEST,0o755)
        wr(t/'solution/solve.sh',"#!/bin/sh\nset -eu\ncat > /work/layout.ps <<'PRINTER_PROC_END'\n"+prog+"PRINTER_PROC_END\nchmod 0644 /work/layout.ps\n",0o755)
        wr(t/'environment/Dockerfile',(R/'images/press/Dockerfile').read_text()+'WORKDIR /work\nCOPY work/ /work/\n')
        sz=sum(p.stat().st_size for p in t.rglob('*') if p.is_file())
        if sz>4550000:raise ValueError('size cap')
        t.rename(R/'candidates'/s)
    cap.update(method='printps',author_variant=variant,ir_size=len(comp.i),size=sz,rawhash=h(src));js(R/'meta'/(s+'.json'),cap);return cap
