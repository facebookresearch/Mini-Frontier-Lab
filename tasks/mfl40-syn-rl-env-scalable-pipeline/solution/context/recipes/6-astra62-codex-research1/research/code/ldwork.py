"""Exercise a native ld policy on actual relocatable objects; independently calculate the linked manifest and differentiate plausible defects."""
from live import *
from pack import TEST,TOML,wr
import tempfile,ast
FOOT="""Install the GNU ld script at `/work/layout.ld` for the supplied GNU binutils 2.40 x86-64 ELF host. The host assembles the workload into ordinary relocatable objects and uses your script as its sole `-T` script; it never invokes a submitted generator. Write the script as the self-contained link policy, without external input beyond the objects passed by the host. The exact assembly construction, linker flags, symbol inspection and section extraction are in the public `/work/host.py`. A successful link on every supplied workload must produce the manifest defined by `expected(job)` in `/work/model.py`. That file also defines the input domain with `valid_job(job)`. Section data in a manifest is lowercase hexadecimal in increasing address order; symbol values and section addresses are integers. Additional symbols and sections the host never inspects are immaterial. All linking is offline.

The public files `/work/example.json` and `/work/example-result.json` are a worked input and its expected linked manifest. To try a job, run `python3 /work/host.py /work/layout.ld /work/example.json`. No solution-specific state from a previous invocation is available."""
RUN="""import sys,json,copy
from pathlib import Path
import host,model,fixtures
mode=sys.argv[1];core=Path('/src');mut=sorted(core.glob('mutation*.ld'));killed=[0]*len(mut);n=0;var=set();ex=None
for seed in ((714392,19523,4171901) if mode=='cap' else (714392,)):
 for i,x in enumerate(fixtures.cases(seed)):
    assert model.valid_job(x),'outside public profile';want=model.expected(copy.deepcopy(x))
    got=host.inspect(str(core/'layout.ld' if mode=='cap' else '/work/layout.ld'),x)
    if want!=got:raise ValueError(str([(k,repr(want.get(k))[:230],repr(got.get(k))[:230]) for k in (set(want)|set(got)) if want.get(k)!=got.get(k)])[:1250])
    var.add(json.dumps(want,sort_keys=True));n+=1
    if ex is None:ex=[x,want]
    if mode=='cap' and seed==714392:
     for j,p in enumerate(mut):
      if killed[j]>=2:continue
      try:bad=host.inspect(str(p),x)
      except Exception:bad=None
      if bad!=want:killed[j]+=1
if mode=='cap':
 assert len(var)>=7 and min(killed,default=0)>=1,(len(var),killed)
 print(json.dumps(dict(example=ex,small_agreement=n,varied=len(var),mutants=killed)))
"""
def build(s,k):
    i=R/'linksrc'/k;st=R/'linkstage'/s;st.mkdir(parents=True,exist_ok=True)
    for f in i.iterdir():shutil.copy(f,st/f.name)
    shutil.copy(R/'ldinspect.py',st/'ldinspect.py');(st/'check.py').write_text(RUN)
    z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=700m','--pids-limit=45','--tmpfs','/tmp:rw,size=50m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(st)+':/src:ro','forge-local-link','python3','/src/check.py','cap'],capture_output=True,timeout=180)
    if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-1350:])
    cap=json.loads(z.stdout);ex=cap.pop('example')
    with tempfile.TemporaryDirectory(dir=R/'work') as temp:
        t=Path(temp)/'task';pu=t/'environment/work';te=t/'tests'
        for dn in (pu,te):
            dn.mkdir(parents=True)
            for nm in ('model.py','host.py','ldinspect.py'):shutil.copy(st/nm,dn/nm)
        wr(t/'instruction.md',(i/'issue').read_text().strip()+'\n\n'+FOOT+'\n');wr(t/'task.toml',TOML)
        for nm,o in zip(('example.json','example-result.json'),ex):wr(pu/nm,json.dumps(o,indent=2)+'\n')
        shutil.copy(st/'fixtures.py',te/'fixtures.py');wr(te/'verify.py',RUN.replace("mode=sys.argv[1];core=Path('/src')","mode='test';core=Path('/tests')"));wr(te/'test.sh',TEST,0o755)
        wr(t/'solution/solve.sh',"#!/bin/sh\nset -eu\ncat > /work/layout.ld <<'OFFLINE_LD_POLICY'\n"+(i/'layout.ld').read_text().rstrip()+"\nOFFLINE_LD_POLICY\n",0o755);wr(t/'environment/Dockerfile',(R/'images/link/Dockerfile').read_text()+'WORKDIR /work\nCOPY work/ /work/\n')
        size=sum(p.stat().st_size for p in t.rglob('*') if p.is_file());assert size<4800000;t.rename(R/'candidates'/s)
    cap.update(method='ldpolicy',size=size);js(R/'meta'/(s+'.json'),cap);return cap
if __name__=='__main__':
    s,k=sys.argv[1:3];(R/'ideas'/s).write_text('ldpolicy|'+(R/'linksrc'/k/'issue').read_text().strip().split('\n')[0][:300])
    print('LD',s,build(s,k),flush=True)
