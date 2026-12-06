from pack import *
from factorcompile import unpack
from single import only_code
from cleanfiles import python
from live import js
FHEAD="""Install an executable at `/usr/local/bin/__SLUG__`. It takes no arguments and reads one UTF-8 JSON object on stdin. The fields are `job` (the domain input described above) and `queries` (an ordered array of pin lists). A pin is `[i,v]` and requires decision i to have integer value v; indices are zero-based. All pins in one list apply together. Queries are independent, not cumulative; an empty list imposes no pins. Return a JSON array on stdout with one answer per query, in order, and exit 0.

The public operating specification is `/work/model.py`: a full plan picks one value per position from `domains(job)`, and `score(job,plan)` returns either None (illegal) or its two total integer costs [a,b]. Different complete vectors count as different plans even when their costs coincide. Consider every legal plan respecting the query's pins. If none exist, that query's answer is an empty array."""
FEND="""Each retained cost pair is reported as `[a,b,count]`, where count is the exact number of compatible complete plans with that pair, not a count of local choices or a count modulo a constant. Entries within a query are in ascending (a,b) order. JSON object key order and formatting do not matter; preserve exact integers and array order.

Inputs include long instances where enumerating all complete plans is impractical. Each individual cost or legality contribution depends on at most five decisions, with small option sets, and the supplied instance profiles admit sparse elimination of local interactions. The command runs from an arbitrary directory as an ordinary user with 30 CPU seconds per input, two CPUs and 4 GiB RAM. See `/work/example.json` and `/work/example-result.json` for a worked request/response."""
FIO={'levels':FHEAD+"""

The input also contains the positive integer `k`. Retain the first k **distinct** cost pairs in ascending lexicographic order (or all if fewer than k); first minimize a, then b. Costs tied at the kth pair count in full. """+FEND,'pareto':FHEAD+"""

Keep the **Pareto frontier** when minimizing both costs. Pair (a,b) is dominated if another achievable pair has both coordinates <= its coordinates and at least one is strictly smaller. Keep every distinct undominated pair for this particular query; no arbitrary choice of representative dominates an equal-cost plan. """+FEND}
def build(s,m,src):
    d=R/'factors/stage'/s;d.mkdir(exist_ok=True);doc,pub,priv,fixture=unpack(src)
    for name,body in [('model.py',pub),('private.py',priv),('fact.py',fixture)]:wr(d/name,body)
    shutil.copy(R/'factor_capture.py',d/'capture.py');shutil.copy(R/'factor_engine.py',d/'engine.py')
    proc=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=1600m','--pids-limit=48','--tmpfs','/tmp:rw,size=64m','-e','MODE='+m,'-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-v',str(d)+':/src:ro',BASE,'python3','/src/capture.py'],capture_output=True,timeout=100)
    if proc.returncode:raise ValueError(proc.stderr.decode(errors='replace')[-1200:])
    cap=json.loads(proc.stdout);rows=cap.pop('rows')
    with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
        t=Path(tmp)/'task';pu=t/'environment/work';test=t/'tests'
        wr(pu/'model.py',pub);wr(test/'model.py',pub)
        for name,v in zip(['example.json','example-result.json'],rows[0]):wr(pu/name,json.dumps(v,ensure_ascii=False,indent=2)+'\n')
        wr(test/'fixtures.py','import json\ndef cases(seed):\n    yield from json.loads('+repr(json.dumps([x for x,y in rows],ensure_ascii=True,separators=(',',':')))+')\n')
        wr(test/'expected.json',json.dumps([y for x,y in rows],ensure_ascii=True,separators=(',',':'))+'\n')
        shutil.copy(R/'checklib.py',test/'checklib.py')
        wr(test/'verify.py',"from checklib import *\nfrom fixtures import cases\nref=json.loads(Path('/tests/expected.json').read_text())\nfor i,(x,want) in enumerate(zip(cases(714392),ref,strict=True)):\n    if dump(run('/usr/local/bin/"+s+"',x,30))!=dump(want):raise ValueError(f'job {i} spectrum differs')\n");wr(test/'test.sh',TEST,0o755)
        lib='/usr/local/lib/'+s
        sol='#!/bin/sh\nset -eu\nmkdir -p '+lib+"\ncat > "+lib+"/costs.py <<'COSTS_END'\n"+priv.rstrip()+'\nCOSTS_END\ncat > '+lib+"/engine.py <<'ENGINE_END'\n"+(R/'factor_engine.py').read_text().rstrip()+'\nENGINE_END\ncat > /usr/local/bin/'+s+" <<'ENTRY_END'\n#!/usr/bin/env python3\nimport sys,json\nsys.path.insert(0,'"+lib+"')\nimport costs,engine\njson.dump(engine.solve(json.load(sys.stdin),'"+m+"',costs),sys.stdout)\nprint()\nENTRY_END\nchmod 0755 /usr/local/bin/"+s+'\n'
        wr(t/'solution/solve.sh',sol,0o755);wr(t/'instruction.md',doc+'\n\n'+FIO[m].replace('__SLUG__',s)+'\n');wr(t/'environment/Dockerfile','FROM '+BASE+'\nWORKDIR /work\nCOPY work/ /work/\n');wr(t/'task.toml',TOML)
        size=sum(p.stat().st_size for p in t.rglob('*') if p.is_file())
        if size>4550000:raise ValueError('size cap')
        t.rename(R/'candidates'/s)
    cap.update(method=m,size=size,small_agreement=len(rows),rawhash=h(src));js(R/'meta'/(s+'.json'),cap);return cap
def one(item):
    s,m,idea=item;p=R/'factors/raw'/(s+'.py');d=R/'factors/err'/s;d.mkdir(exist_ok=True)
    if (R/'candidates'/s).exists():return
    (R/'ideas'/s).write_text(m+'|'+idea);problem=''
    for a in range(3):
        try:
            if not a and p.exists():src=p.read_text()
            else:
                msg='Produce a complete module. Design a realistic bounded-width model for '+s+'. Seed brief (adapt to local effects; do not model a dense NP-hard unconstrained graph): '+idea
                if p.exists():msg+='\nRepair previously attempted module which failed validation, do not remove its substantive mechanism:\n'+p.read_text()+'\nProblem: '+problem
                src=python(only_code((R/'factor.prompt').read_text(),msg,'d',False,11000,.55 if not a else .30),'domains');compile(src,s,'exec');p.write_text(src)
            cap=build(s,m,src);print('FACTOR',s,cap,flush=True);return
        except Exception as e:
            problem=traceback.format_exc()[-1600:];wr(d/f'try{a}',problem);print('FACTERR',s,a,repr(e)[:135],flush=True)
if __name__=='__main__':
    items=[tuple(l.split('|',2)) for l in (R/sys.argv[1]).read_text().splitlines() if l.strip()]
    with F.ThreadPoolExecutor(int(sys.argv[2])) as ex:list(ex.map(one,items))
