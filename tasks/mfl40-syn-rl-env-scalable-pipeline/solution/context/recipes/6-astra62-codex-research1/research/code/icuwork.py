"""Package an immutable ICU rule-source deployment, cross-checking native collation/segmentation against an independent finite specification."""
from live import *
from pack import TEST,TOML,wr
import tempfile
ICUIO="""Install the self-contained UTF-8 ICU rule source at `/work/policy.rules`. The native host opens the contents of that file with the ICU 72.1 rule compiler on every job; it does not run a submitted program or load additional rule files. The public `/work/host.py` defines the host call, and `/work/model.py` defines the admitted inputs with valid_job and the exact observations with expected. Compare lists and integer values exactly. A worked input and its result are in `/work/example.json` and `/work/example-result.json`. Run `python3 /work/host.py /work/policy.rules /work/example.json` to inspect the native result."""
RUN="""import os,json,copy
from pathlib import Path
import host,model,fixtures
cap=os.environ.get('ICU_CAPTURE')=='1';solution='/src/rules.txt' if cap else '/work/policy.rules';bad=sorted(Path('/src').glob('bad*.txt')) if cap else [];kills=[0]*len(bad);n=0;var=set();ex=None
for seed in ((714392,19523,42533) if cap else (714392,)):
 for job in fixtures.cases(seed):
  assert model.valid_job(job)
  r=host.render(solution,job);w=model.expected(copy.deepcopy(job))
  if r!=w:raise ValueError(str([job,r,w])[:1650])
  var.add(json.dumps(w));n+=1
  if ex is None and w and len(str(job))<500 and len(w)>=2:ex=[job,w]
  for i,p in enumerate(bad):
   if kills[i]<3 and host.render(p,job)!=w:kills[i]+=1
if cap:
 assert len(var)>10 and len(kills)>=3 and min(kills)>0,(len(var),kills)
 print(json.dumps(dict(comparisons=n,distinct=len(var),mutants=kills,example=ex)))
"""
def build(s,k):
    src=R/'icusrc'/k;st=R/'icustage'/s;st.mkdir(parents=True,exist_ok=True)
    for n in ['rules.txt','model.py','fixtures.py','issue']+[k.name for k in src.glob('bad*.txt')]:shutil.copy(src/n,st/n)
    shutil.copy(R/'icuhost.py',st/'host.py');(st/'check.py').write_text(RUN)
    z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=600m','--pids-limit=40','-e','PYTHONDONTWRITEBYTECODE=1','-e','ICU_CAPTURE=1','-v',str(st)+':/src:ro','forge-local-icu','python3','/src/check.py'],capture_output=True,timeout=150)
    if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-1950:])
    v=json.loads(z.stdout);ex=v.pop('example');assert ex
    with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
        t=Path(tmp)/'task';pu=t/'environment/work';te=t/'tests';pu.mkdir(parents=True);te.mkdir()
        for dst in (pu,te):
            for name in ('host.py','model.py'):shutil.copy(st/name,dst/name)
        for name,obj in zip(('example.json','example-result.json'),ex):wr(pu/name,json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
        wr(t/'instruction.md',(st/'issue').read_text().strip()+'\n\n'+ICUIO+'\n');wr(t/'task.toml',TOML);wr(t/'environment/Dockerfile',(R/'images/icu/Dockerfile').read_text()+'WORKDIR /work\nCOPY work/ /work/\n');wr(t/'solution/solve.sh',"#!/bin/sh\nset -eu\ncat > /work/policy.rules <<'ICU_POLICY_END'\n"+(st/'rules.txt').read_text().rstrip()+'\nICU_POLICY_END\n',0o755)
        shutil.copy(st/'fixtures.py',te/'fixtures.py');wr(te/'test.sh',TEST,0o755);wr(te/'verify.py',RUN.replace("cap=os.environ.get('ICU_CAPTURE')=='1'","cap=False"))
        v.update(method='icupolicy',size=sum(f.stat().st_size for f in t.rglob('*') if f.is_file()));t.rename(R/'candidates'/s)
    js(R/'meta'/(s+'.json'),v);print('ICU',s,v,flush=True)
if __name__=='__main__':
    s,k=sys.argv[1:3];(R/'ideas'/s).write_text('icupolicy|'+(R/'icusrc'/k/'issue').read_text().strip().splitlines()[0][:320]);build(s,k)
