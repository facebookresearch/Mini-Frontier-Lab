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
