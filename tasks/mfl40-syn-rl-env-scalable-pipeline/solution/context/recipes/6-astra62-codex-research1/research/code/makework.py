from pack import *
from makecompile import compile_make
from live import js
MAKEIO="""Install a GNU Make 4.3 include fragment at `/work/policy.mk`. For one job the host defines a simply expanded variable `CFG_<key>` for each input key, then includes your fragment once and reads `$(strip $(PLAN))` as an ordered vector of words. Every key is a nonempty ASCII atom from `[A-Za-z0-9_./@+-]`. Input and output words use `[A-Za-z0-9_./@+:=~|-]` and are nonempty; an input variable contains zero or more whitespace-separated words, and an absent input key supplies an empty vector. The host runs in the C locale with built-in rules and variables disabled (`make -rR`). The fragment must compute the plan during makefile evaluation using GNU Make itself; no recipes, shell commands, generated helper files or external programs are needed or available for the computation. The allowance is 10 CPU seconds per supplied job.

The authoritative policy for decoded input vectors is `evaluate(job)` in `/work/model.py`. Match the resulting word vector exactly, including multiplicity and order; separating whitespace is normalized. `/work/example.json` and `/work/example-result.json` give a worked example in decoded form."""
def build(s,src):
    d=R/'mk/stage'/s;d.mkdir(exist_ok=True);doc,pub,prog,fixtures,ir=compile_make(src)
    for name,body in [('model.py',pub),('policy.mk',prog),('fixtures.py',fixtures)]:wr(d/name,body)
    shutil.copy(R/'makecheck.py',d/'makecheck.py');shutil.copy(R/'make_capture.py',d/'capture.py')
    z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=800m','--pids-limit=32','--tmpfs','/tmp:rw,size=50m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(d)+':/src:ro','forge-local-make','python3','/src/capture.py'],capture_output=True,timeout=150)
    if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-1500:])
    cap=json.loads(z.stdout);ex=cap.pop('example')
    with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
        t=Path(tmp)/'task';pu=t/'environment/work';te=t/'tests'
        wr(t/'instruction.md',doc+'\n\n'+MAKEIO+'\n');wr(t/'task.toml',TOML)
        for dst in [pu/'model.py',te/'model.py']:wr(dst,pub)
        for nm,v in zip(('example.json','example-result.json'),ex):wr(pu/nm,json.dumps(v,indent=2,ensure_ascii=True)+'\n')
        wr(te/'fixtures.py',fixtures);shutil.copy(R/'makecheck.py',te/'makecheck.py')
        wr(te/'verify.py',"import makecheck,model,fixtures\nfor i,x in enumerate(fixtures.cases(714392)):\n    makecheck.check('/work/policy.mk',x,model.evaluate(x))\n");wr(te/'test.sh',TEST,0o755)
        wr(t/'solution/solve.sh',"#!/bin/sh\nset -eu\ncat > /work/policy.mk <<'MAKE_INCLUDE_END'\n"+prog+"MAKE_INCLUDE_END\nchmod 0644 /work/policy.mk\n",0o755)
        wr(t/'environment/Dockerfile',(R/'images/make/Dockerfile').read_text()+'WORKDIR /work\nCOPY work/ /work/\n')
        sz=sum(p.stat().st_size for p in t.rglob('*') if p.is_file())
        if sz>4550000:raise ValueError('size cap')
        t.rename(R/'candidates'/s)
    cap.update(method='make',ir_size=ir,size=sz,rawhash=h(src));js(R/'meta'/(s+'.json'),cap);return cap
