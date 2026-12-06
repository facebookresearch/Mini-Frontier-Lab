cat > /tmp/lab/bridge.tpl <<'PY'
"""Black-box device migration. Interpret both submitted representations through their public contracts."""
import json,os,sys,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'spec'))
import legacy,device,profiles
MODE='__MODE__'
if MODE=='compile':import runtime
else:import semantics
SEEDS=__SEEDS__
STAGES=__STAGES__
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))
def wire(x):return json.loads(canon(x))
def one(seed,level,capture=False):
    original=wire(profiles.make(seed,level))
    if not legacy.valid(original):raise ValueError('producer violates public legacy data model')
    source=bytes(legacy.encode(original))
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);os.chown(folder,65534,65534)
        inp=folder/'capture.bin';inp.write_bytes(source);inp.chmod(0o644)
        job=folder/'restored.json';target=folder/'image.bin'
        p=subprocess.run([sys.executable,'-B','/work/convert.py',str(inp),str(job),str(target)],cwd=d,user=65534,group=65534,extra_groups=(),
            capture_output=True,timeout=120,env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':d,'LC_ALL':'C.UTF-8','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
        if p.returncode:raise ValueError(f'conversion exited {p.returncode}: {p.stderr[-650:]!r}')
        obj=json.loads(job.read_bytes());canon(obj)
        if not legacy.valid(obj) or bytes(legacy.encode(obj))!=source:raise ValueError('source description does not round-trip')
        payload=target.read_bytes();value=wire(device.read_image(payload,obj))
        if MODE=='compile':
            if not runtime.shape(obj,value):raise ValueError('target structure violates public contract')
            for q in runtime.probes(obj, seed^0x2a76634e8a53):
                if canon(runtime.run_source(obj,wire(q)))!=canon(runtime.run_target(value,wire(q))):raise ValueError('deployed target changes observable behavior')
        elif not semantics.accept(obj,value):raise ValueError('consumed deployment image is not a valid reconstruction')
        if capture:
            (Path('/capture')/'example-input.bin').write_bytes(source)
            (Path('/capture')/'example-job.json').write_text(json.dumps(obj,indent=1)+'\n')
            (Path('/capture')/'example-image.bin').write_bytes(payload)
            (Path('/capture')/'example-value.json').write_text(json.dumps(value,indent=1)+'\n')
        return source
def main(capture=False,extra=False):
    ss=([83357435455,194841116,3121923403,53018386491,322307420042,11926256880352,702178400631,109568812695] if extra else SEEDS)
    distinct=set()
    for i,seed in enumerate(ss):
        level=(i%4+1) if extra else STAGES[i]
        try:distinct.add(one(seed,level,capture and i==0))
        except Exception as exc:raise RuntimeError(f'seed={seed}, level={level}') from exc
    if capture:(Path('/capture')/'diversity.json').write_text(json.dumps(dict(distinct=len(distinct))))
    print(f'{len(ss)} images converted correctly')
if __name__=='__main__':main()
PY
cat > /tmp/lab/bridge_pack.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,time,json,re,shutil,tempfile,random,traceback,subprocess,ast
from pack import R,write,dg,TEST,TOML
from sample import read
B=R/'bridge'
def build(w,st):
 base=w.name;nm=base+'-migration';p=R/'cand'/base;dest=R/'cand'/nm;fam=st['fam'];core='compile' if fam=='compile' else 'inv'
 if not p.is_dir() or dest.exists():return
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='ship-') as td:
   t=Path(td);d=t/'task';pub=d/'environment/work';test=d/'tests';sp=test/'spec';cap=t/'cap';cap.mkdir()
   srcmod='runtime.py' if core=='compile' else 'semantics.py'
   for loc in (pub,sp):
    for f in [srcmod,'profiles.py']:write(loc/f,(p/'environment/work'/f).read_text())
    for f,side in [('legacy.py','source'),('device.py','target')]:write(loc/f,(w/(side+'.public.py')).read_text())
   sol=d/'solution'
   for f,side in [('read_source.py','source'),('write_device.py','target')]:write(sol/f,(w/(side+'.inverse.py')).read_text())
   # The parent's actual, already demonstrated solver becomes one step of the migration.
   program=(p/'solution/solve.sh').read_text().split("<<'REFERENCE_END'\n",1)[1].split('\nREFERENCE_END\n',1)[0]
   write(sol/'compute_result.py',program)
   fn='compile_source' if core=='compile' else 'solve'
   wrapper=f'''import json,sys
from pathlib import Path
from read_source import load_input
from write_device import emit_image
from compute_result import {fn}
def main():
    src,restored,deployed=map(Path,sys.argv[1:])
    logical=load_input(src.read_bytes())
    restored.write_text(json.dumps(logical,allow_nan=False)+'\\n')
    result={fn}(logical)
    deployed.write_bytes(bytes(emit_image(result,logical)))
if __name__=='__main__':main()
'''
   write(sol/'convert.py',wrapper);files=['read_source.py','write_device.py','compute_result.py','convert.py']
   write(sol/'solve.sh','#!/bin/bash\nset -euo pipefail\n'+'\n'.join(f'install -m 0644 /solution/{k} /work/{k}' for k in files)+'\n',0o755)
   rng=random.Random(int(st['hash'][:15],16));ss=[rng.randrange(1<<62) for _ in range(14)];stages=[1,1,1,2,2,2,2,3,3,3,4,4,4,4]
   write(test/'verify.py',(R/'bridge.tpl').read_text().replace('__MODE__',core).replace('__SEEDS__',repr(ss)).replace('__STAGES__',repr(stages)))
   write(test/'test.sh',TEST,0o755)
   write(d/'task.toml',TOML.replace('__CATEGORY__','software-engineering'))
   write(d/'environment/Dockerfile',(p/'environment/Dockerfile').read_text())
   for k in files:shutil.copyfile(sol/k,pub/k)
   img='lab-math' if fam=='opt' else 'python:3.12-slim-bookworm';cid='mb-'+os.urandom(6).hex()
   cmd=['docker','run','--rm','--name',cid,'--network','none','--cpus','1.5','--memory','2g','--pids-limit','128','--read-only','--tmpfs','/tmp:rw,exec,mode=1777,size=320m','-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-v',f'{pub}:/work:ro','-v',f'{test}:/tests:ro','-v',f'{cap}:/capture:rw',img,'python3','-B','-c',"import sys;sys.path.insert(0,'/tests');import verify;verify.main(capture=True);verify.main(extra=True)"]
   try:ret=subprocess.run(cmd,capture_output=True,timeout=115)
   except subprocess.TimeoutExpired:
    subprocess.run(['docker','rm','-f',cid],capture_output=True,timeout=20);raise ValueError('adapter capture/fuzz timeout')
   if ret.returncode:raise ValueError(ret.stderr.decode(errors='replace')[-2600:])
   for k in files:(pub/k).unlink()
   for f in cap.glob('example*'):shutil.copyfile(f,pub/f.name)
   stats=json.loads((cap/'diversity.json').read_text());assert stats['distinct']>=4
   doc='# '+base.replace('-',' ').title()+': migrate field exports to the deployment image\n\n'
   # Use domain wording but drop old deliverable requirements; the original public semantics remains authoritative.
   orig=(p/'instruction.md').read_text().split('Implement **/work/')[0].strip()
   orig='\n'.join(l for l in orig.splitlines() if not l.startswith('#') and not re.search(r'/work/|command.line|profiles.py',l,re.I)).strip()
   if orig:doc+=orig+'\n\n'
   doc+='''The field exporter and the consuming runtime use different native representations. Implement **/work/convert.py**. For each capture the operator runs `python3 /work/convert.py INPUT.bin RESTORED.json IMAGE.bin` with three absolute paths from a writable working directory. Read the existing input and create both named output files; exit 0 within 120 seconds. The command runs as an ordinary user. stdout and stderr are not compared.

1. Recover the logical source record and write it as UTF-8 JSON in RESTORED.json. The authoritative source layout and structural check are the public writer `encode(job)` and predicate `valid(job)` in **/work/legacy.py**. On the restored JSON value, valid must hold and bytes(encode(job)) must reproduce the complete input file. Any such source record meeting the downstream conditions is acceptable.
2. Calculate the required deployment result for that restored job and encode it in IMAGE.bin. The receiving implementation **/work/device.py** defines how this file is interpreted: `read_image(image_bytes, job)` must successfully return a finite JSON logical result. The reader defines the layout, not a preferred byte string. Any image whose interpreted value satisfies the following condition is accepted.

'''
   if core=='inv':doc+='The exact logical requirement is **accept(job, value) in /work/semantics.py**. Any witness satisfying that predicate for the restored job is correct.\n'
   else:doc+='The exact logical requirement is given by **/work/runtime.py**: shape(job,value) must hold and for every supported query q the JSON value of run_target(value,q) must equal run_source(job,q). Query contexts are the JSON values from probes(job, seed) for any nonnegative 63-bit seed; array order and scalar types matter, object order and whitespace do not.\n'
   doc+='\nThe capture workload is the bytes produced by the public writer for the JSON form of make(seed, level) from **/work/profiles.py**, with nonnegative 63-bit seeds and levels 1 through 4. You may import the public modules. A matched example is supplied as /work/example-input.bin, /work/example-job.json, /work/example-image.bin and /work/example-value.json (the interpreted deployment value).\n'
   write(d/'instruction.md',doc);assert sum(x.stat().st_size for x in d.rglob('*') if x.is_file())<4700000
   os.rename(d,dest);h=dg(dest);info=read(R/'work'/(base+'.info'))
   write(R/'work'/(nm+'.info'),json.dumps(dict(fam='bridge',core=base,slug=nm,idea=info['idea'],parent=st['hash'])))
   write(R/'stats'/(nm+'.json'),json.dumps(dict(hash=h,fam='bridge',core=base,parent=st['hash'],**stats)))
   write(R/'probe'/(nm+'.json'),json.dumps(dict(ok=True,n=8,hash=h,kind='independent migration replay')))
   print(time.strftime('%H:%M:%S'),'migration ready',nm,flush=True)
 except Exception as e:write(w/'pack.err',traceback.format_exc()[-3500:]);print('migration failed',nm,str(e).replace('\n',' ')[-180:],flush=True)
def main():
 seen={};pending={}
 with ThreadPoolExecutor(8) as ex:
  while not (R/'BRIDGE_STOP').exists():
   pending={k:v for k,v in pending.items() if not v.done()}
   for w in B.iterdir():
    if not w.is_dir() or w.name in pending or (R/'cand'/(w.name+'-migration')).exists():continue
    files=[w/(s+'.'+d+'.py') for s in ('source','target') for d in ('public','inverse')]
    if not all(f.exists() for f in files):continue
    key=tuple(f.stat().st_mtime_ns for f in files)
    if seen.get(w.name)==key:continue
    st=read(R/'stats'/(w.name+'.json'));seen[w.name]=key;pending[w.name]=ex.submit(build,w,st)
   time.sleep(3)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u bridge_pack.py > logs/bridge-pack 2>&1