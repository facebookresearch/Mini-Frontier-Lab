from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,time,os,tempfile,traceback,shutil,re,random,hashlib,subprocess,ast
from pack import R,TOML,TEST,write,sections,dg
from synthc import translate
from numeric_normalize import normalize
from modwrite import code,doc
from sample import read
S=R/'synth'
SOL="""import sys,json
from pathlib import Path
from symengine import recover
from readback import accepts
if __name__=='__main__':
    job=json.loads(Path(sys.argv[1]).read_bytes())
    source=Path(__file__).with_name('equations.py').read_text()
    print(json.dumps(recover(job,source,accepts)))
"""
def make(n,info):
 w=S/n;w.mkdir(exist_ok=True);p=R/'raw'/(n+'.txt');dest=R/'cand'/n
 if dest.exists():return
 try:
  raw=p.read_text();s=sections(raw)
  model=code(s.get('CONTRACT',raw),'measure');prof=code(s.get('PROFILE',raw),'make')
  assert model and prof,'missing model/profile'
  model=normalize(model);c=translate(model)
  o=s.get('OVERVIEW') or ast.get_docstring(next(f for f in ast.parse(model).body if isinstance(f,ast.FunctionDef) and f.name=='measure')) or ''
  assert len(o)>75,'missing substantive overview'
  # If the original writer references the internal Python spelling, clarify exact mapping to public C ABI.
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='synth-') as td:
   t=Path(td);d=t/'task';pub=d/'environment/work';tests=d/'tests';spec=tests/'spec';sol=d/'solution';cap=t/'out';cap.mkdir()
   for loc in (pub,spec):write(loc/'readback.c',c)
   write(pub/'readback.py',(R/'readback.py').read_text());write(spec/'profiles.py',prof)
   for k,st in [('equations.py',model),('symengine.py',(R/'symengine.py').read_text()),('recover.py',SOL)]:write(sol/k,st);write(pub/k,st)
   write(sol/'solve.sh',"#!/bin/bash\nset -euo pipefail\ninstall -m 0644 /solution/{recover.py,symengine.py,equations.py} /work/\n",0o755)
   rng=random.Random(int(hashlib.sha256(n.encode()).hexdigest()[:14],16));seeds=[rng.randrange(1<<62) for _ in range(9)];levels=[1,1,2,2,2,3,3,4,4]
   write(tests/'verify.py',(R/'synth.tpl').read_text().replace('__SEEDS__',repr(seeds)).replace('__STAGES__',repr(levels)))
   write(tests/'test.sh',TEST,0o755);write(d/'task.toml',TOML.replace('__CATEGORY__','software-engineering'))
   write(d/'environment/Dockerfile',(R/'build-synth/Dockerfile').read_text()+'WORKDIR /work\nCOPY work/ /work/\nRUN cc -O2 -std=c99 -shared -fPIC /work/readback.c -o /work/libreadback.so\n')
   name='calib-'+os.urandom(5).hex()
   cmd=['docker','run','--rm','--name',name,'--network','none','--read-only','--cpus','1.2','--memory','2g','--pids-limit','128','--tmpfs','/tmp:rw,exec,mode=1777,size=128m','-e','PYTHONDONTWRITEBYTECODE=1','-v',f'{pub}:/work:rw','-v',f'{tests}:/tests:ro','-v',f'{cap}:/capture:rw','lab-synth','bash','-c',"""set -e
cc -O2 -std=c99 -shared -fPIC /work/readback.c -o /work/libreadback.so
python3 -B -c "import sys;sys.path.insert(0,'/tests');import verify;verify.main(capture=True);verify.main(extra=True)"
"""]
   try:r=subprocess.run(cmd,capture_output=True,timeout=90)
   except subprocess.TimeoutExpired:
    subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=20);raise ValueError('symbolic solution/reference or generator exceeded preflight budget')
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-1700:])
   stats=json.loads((cap/'diversity.json').read_text());assert stats['distinct']>=5 and stats['slowest']<15,'insufficient margin or diversity'
   for k in ('equations.py','symengine.py','recover.py','libreadback.so'):(pub/k).unlink()
   for f in cap.glob('example*'):shutil.copyfile(f,pub/f.name)
   text=o.strip()+"""

Implement **/work/recover.py**. The commissioning tool runs `python3 /work/recover.py JOB.json` from a separate working directory. Read that file and print one JSON array of integer settings to stdout, exiting 0 within 75 seconds per job. The process runs as an ordinary user. Python 3.12, a C compiler and z3-solver==5.3.2.0 are available.

A job is a JSON object with `config` (the known integer vector c), `bounds` (one inclusive [lower, upper] pair per setting, in settings-vector order) and `observations` (a list of {"probe": q, "reading": integer} records). The unknown vector x is the ordered array of settings to recover. These names also specify the roles of the three logical arguments when discussing the forward calculation as measure(x,q,c). Jobs are well-formed and feasible: at least one setting vector within the supplied bounds reproduces all recorded readings exactly. There are 1–96 unknowns, 1–256 observations, and at most 1024 integer entries in a known vector. Bounds, config entries and probe entries have magnitude at most 2^40.

The precise observation law is the **measurement** function in **/work/readback.c**, built into **/work/libreadback.so**. With your candidate as settings, the recorded probe and the job config (and their respective lengths), its returned integer must equal the recorded reading for *every* observation. Any in-bounds vector satisfying those equations is valid; matching an original but unobserved setting, a preferred ordering among solutions, or an optimization criterion is not required. The public Python wrapper **/work/readback.py** exposes reading(settings, probe, config) and accepts(job, settings). A worked record and one feasible assignment are in **/work/example.json** and **/work/example-result.json**. Run `python3 /work/readback.py /work/example.json /work/example-result.json` to replay them.
"""
   write(d/'instruction.md',text);assert sum(f.stat().st_size for f in d.rglob('*') if f.is_file())<4700000
   os.rename(d,dest);h=dg(dest);write(R/'stats'/(n+'.json'),json.dumps(dict(hash=h,fam='synth',**stats)));write(R/'probe'/(n+'.json'),json.dumps(dict(ok=True,n=5,hash=h,kind='fresh planted observations replayed against compiled C; inverse gets observations only')))
   (R/'err'/(n+'.txt')).unlink(missing_ok=True);(w/'error').unlink(missing_ok=True)
   print(time.strftime('%H:%M:%S'),'synth ready',n,stats,flush=True)
 except Exception as e:write(w/'error',traceback.format_exc()[-2800:]);print('synth reject',n,str(e).replace('\n',' ')[-150:],flush=True)
def main():
 seen={};pending={}
 with ThreadPoolExecutor(8) as ex:
  while not (R/'SYNTH_STOP').exists():
   pending={k:v for k,v in pending.items() if not v.done()}
   for f in (R/'raw').glob('*.txt'):
    n=f.stem
    from author import deny
    if deny.search(n):continue
    try:stamp=f.stat().st_mtime_ns
    except FileNotFoundError:continue
    if n in pending or seen.get(n)==stamp or (R/'cand'/n).exists():continue
    info=read(R/'work'/(n+'.info'))
    if info.get('fam')!='synth':continue
    seen[n]=stamp;pending[n]=ex.submit(make,n,info)
   time.sleep(3)
if __name__=='__main__':main()
