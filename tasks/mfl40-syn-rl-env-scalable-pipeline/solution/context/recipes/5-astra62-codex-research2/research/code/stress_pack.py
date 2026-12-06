from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile,os,sys,json,shutil,random,time,traceback,re,subprocess,hashlib
from pack import R,dg,write,TEST,TOML,sections
from modwrite import code
from sample import read
D=R/'stress'
def one(w,kind):
 n=w.name;nm=n+'-at-scale';dest=R/'cand'/nm;f=R/'raw'/(n+'.txt')
 if dest.exists():return
 try:
  sc=sections(f.read_text());src=code(sc.get('CONTRACT',''),'evaluate')
  prog=(w/'optimized.py').read_text() if kind=='new' else code(sc.get('PROGRAM',''),'solve')
  assert src and prog
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='stress-') as tmp:
   t=Path(tmp);d=t/'task';pub=d/'environment/work';sp=d/'tests/spec';out=t/'out';out.mkdir();sol=d/'solution';cap=t/'model'
   for loc in (pub,sp,cap):write(loc/'semantics.py',src);write(loc/'workloads.py',(w/'workload.py').read_text())
   write(cap/'optimized.py',prog)
   cid='stress-'+os.urandom(5).hex();q=['docker','run','--rm','--name',cid,'--network','none','--cpus','1','--memory','1600m','--pids-limit','64','--read-only','--tmpfs','/tmp:rw,size=100m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-e','CALIB_SEED='+str(int(hashlib.sha256(n.encode()).hexdigest()[:13],16)),'-v',str(cap)+':/job:ro','-v',str(out)+':/out:rw','-v',str(R/'stress_calibrate.py')+':/calibrate.py:ro','python:3.12-slim-bookworm','python3','-B','/calibrate.py']
   try:r=subprocess.run(q,capture_output=True,timeout=360)
   except subprocess.TimeoutExpired:
    subprocess.run(['docker','rm','-f',cid],capture_output=True);raise ValueError('full calibration exceeded six minutes')
   if (out/'curve.json').exists():shutil.copyfile(out/'curve.json',w/(kind+'.curve'))
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-1100:] or str(r.returncode))
   cert=json.loads((out/'cert.json').read_text());write(w/(kind+'.cert'),json.dumps(cert));N=cert['maximum']
   for k in ['example.json','example-result.json']:shutil.copyfile(out/k,pub/k)
   write(d/'tests/cases.json',json.dumps([[a['seed'],a['n'],a['kind'],a['digest']] for a in cert['main']]))
   write(d/'tests/verify.py',(R/'stress_verify.tpl').read_text());write(d/'tests/test.sh',TEST,0o755)
   write(d/'task.toml',TOML.replace('__CATEGORY__','software-engineering'));write(d/'environment/Dockerfile','FROM python:3.12-slim-bookworm\nWORKDIR /work\nCOPY work/ /work/\n')
   program=prog.rstrip()+"""\nif __name__=='__main__':
 import json,sys
 from pathlib import Path
 print(json.dumps(solve(json.loads(Path(sys.argv[1]).read_bytes())),allow_nan=False))
"""
   write(sol/'compute.py',program);write(sol/'solve.sh','#!/bin/bash\nset -euo pipefail\ninstall -m 0644 /solution/compute.py /work/compute.py\n',0o755)
   overview=sc.get('OVERVIEW','').split('Implement **')[0]
   # Preserve only the natural problem explanation, not earlier sizes/CLI contracts.
   para=[a for a in overview.split('\n\n') if a.strip() and not re.search(r'/work/|\bscale\b|seconds|profiles?\.py|guaranteed|\bCPU\b|\boutput file\b',a,re.I)]
   subject='\n\n'.join(para[:3])[:2400]
   doc='# Bring the '+n.replace('-',' ')+' report within the production CPU budget\n\n'+subject+'\n\n'
   doc+=f"""Implement **/work/compute.py**. The worker runs `python3 /work/compute.py INPUT.json` with an absolute input filename from a separate working directory. Exit 0 and print one finite JSON value to stdout. It must match **evaluate(job) in /work/semantics.py**, evaluated on the JSON input. This public direct implementation is the exact definition of all field semantics, ties, ordering and boundary cases. JSON object key order and whitespace do not matter; list order and scalar representation (including integer versus floating point) do. You may import its helpers.

The production workload, including the four different record patterns, is specified by **make(seed, n, kind) in /work/workloads.py**. Support its JSON outputs for nonnegative 63-bit seeds, n from 16 through {N} inclusive, and kind in 0,1,2,3. Only the job is passed to the worker. A small example and expected result are **/work/example.json** and **/work/example-result.json**.

Your computation has **4 CPU seconds per invocation** and a 100-second wall-clock limit, including program startup, reading the file and producing the output. Runs use an ordinary unprivileged user with Python 3.12 and its standard library. The direct procedure is useful as a small-case oracle; the same definition applies to the full-size inputs. No specific optimization technique is required.
"""
   write(d/'instruction.md',doc);assert sum(f.stat().st_size for f in d.rglob('*') if f.is_file())<4700000
   os.rename(d,dest);h=dg(dest);info=read(R/'work'/(n+'.info'))
   write(R/'work'/(nm+'.info'),json.dumps(dict(fam='stress',slug=nm,core=n,idea=info['idea'])))
   mx=max(a['fast'] for a in cert['main']+cert['fresh']);slowest=max(a['base'] for a in cert['main'])
   write(R/'stats'/(nm+'.json'),json.dumps(dict(fam='stress',core=n,hash=h,distinct=cert['distinct'],max_n=N,optimized_max=mx,direct_max=slowest,outside_budget=cert['slow'])))
   write(R/'probe'/(nm+'.json'),json.dumps(dict(hash=h,ok=True,n=3,kind='three independent workload comparisons to measured direct implementation including max size',fast_max=mx,base_max=slowest)))
   print(time.strftime('%H:%M:%S'),'proven gap',nm,N,mx,slowest,flush=True)
 except Exception as e:write(w/(kind+'.error'),str(e)[-1700:]);print('stress reject',n,kind,str(e).replace('\n',' ')[-125:],flush=True)
def main():
 seen=set();pend={};rng=random.Random(783)
 with ThreadPoolExecutor(5) as ex:
  while not (R/'STRESS_STOP').exists():
   pend={n:f for n,f in pend.items() if not f.done()};opts=[]
   for f in D.glob('*/workload.py'):
    w=f.parent;n=w.name
    if (R/'cand'/(n+'-at-scale')).is_dir() or n in pend:continue
    kind='new' if (w/'optimized.py').is_file() and (n,'new') not in seen else 'initial'
    if (n,kind) in seen:continue
    opts.append((rng.random(),w,kind))
   opts.sort()
   for _,w,k in opts[:max(0,5-len(pend))]:seen.add((w.name,k));pend[w.name]=ex.submit(one,w,k)
   time.sleep(4)
if __name__=='__main__':main()
