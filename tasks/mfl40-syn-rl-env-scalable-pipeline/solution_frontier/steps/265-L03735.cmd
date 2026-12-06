cat > stress_calibrate.py <<'PY'
"""Calibrate actual CPU on the direct computation, cross-check optimized implementation and freeze direct outputs."""
import os,sys,signal,time,json,hashlib,random,math
from pathlib import Path
sys.path.insert(0,'/job');import semantics,workloads,optimized
O=Path('/out')
def dump(o):return json.dumps(o,ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
class Budget(Exception):pass
def timeout(*a):raise Budget
signal.signal(signal.SIGPROF,timeout)
def clocked(fun,b):
 signal.setitimer(signal.ITIMER_PROF,b)
 try:
  start=time.process_time();out=fun();return out,time.process_time()-start
 finally:signal.setitimer(signal.ITIMER_PROF,0)
def test(seed,n,k,limit=26,fastlimit=2.7):
 job,t=clocked(lambda:dump(workloads.make(seed,n,k)),2.0)
 if len(job)>22000000:raise ValueError('input too big')
 a=json.loads(job);b=json.loads(job)
 o,sec=clocked(lambda:optimized.solve(a),fastlimit)
 g,slow=clocked(lambda:semantics.evaluate(b),limit)
 so,sg=dump(o),dump(g)
 if so!=sg:raise ValueError(f'optimized != direct at n={n}, shape={k}: '+so[:125]+' vs '+sg[:125])
 if len(sg)>4000000:raise ValueError('output too large')
 return dict(seed=seed,n=n,kind=k,fast=round(sec,5),base=round(slow,5),input_bytes=len(job),output_bytes=len(sg),digest=sha(sg)),job,sg
def main():
 rng=random.Random(int(os.environ['CALIB_SEED']));trialseed=rng.randrange(1<<59);curve=[];maximum=None
 for n in [40,160,512,1408,3328,8192,17280,32768,65536]:
  try:a,_,_=test(trialseed,n,0)
  except Budget:
   if not curve:raise ValueError('even smallest workload exceeded exploration bound')
   left=curve[-1]['n'];right=n
   for _ in range(5):
    mid=(left+right)//2
    if mid<=left:break
    try:m,_,_=test(trialseed,mid,0)
    except Budget:right=mid;continue
    curve.append(m)
    if 6.4<=m['base']<=23:maximum=mid;break
    left=mid
   break
  curve.append(a);(O/'curve.json').write_text(dump(curve))
  if a['base']>=6.4:
   maximum=n;break
  if n>=8192 and a['base']<0.018 and a['input_bytes']<50000:break
 if not maximum:raise ValueError('no directly demonstrated CPU gap before size cap; curve '+str([(x['n'],x['base'],x['fast']) for x in curve]))
 cand=curve[-1]
 if cand['fast']>=1.9 or cand['base']<7*max(.005,cand['fast']):raise ValueError('insufficient reference headroom')
 specs=[];extra=[];distinct=set();slow=0
 for i,(n,k) in enumerate([(29,0),(40,1),(51,2),(62,3),(90,1),(min(160,maximum),2),(maximum,0),(maximum*3//4,1),(maximum,2),(maximum*4//5,3),(maximum,0),(maximum,1),(51,3),(maximum//2,1),(maximum,0)]):
  seed=rng.randrange(1<<62)
  rec,job,result=test(seed,n,k,46,2.7)
  if rec['fast']>=2.2:raise ValueError('optimized peak lacks margin')
  if i==0:(O/'example.json').write_text(job+'\n');(O/'example-result.json').write_text(result+'\n')
  if i<12:specs.append(rec);distinct.add(rec['digest']);slow+=int(rec['base']>5.6)
  else:extra.append(rec)
 if slow<2 or len(distinct)<5:raise ValueError('need ≥2 full instances actually too slow for direct worker, ≥5 different outputs')
 (O/'cert.json').write_text(dump(dict(maximum=maximum,curve=curve,main=specs,fresh=extra,slow=slow,distinct=len(distinct))))
if __name__=='__main__':main()
PY
cat > stress_verify.tpl <<'PY'
from pathlib import Path
import json,sys,subprocess,resource,tempfile,os,hashlib
D=Path(__file__).absolute().parent;sys.path.insert(0,str(D/'spec'))
import semantics,workloads
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)
def limits():resource.setrlimit(resource.RLIMIT_CPU,(4,5))
def main():
 cases=json.loads((D/'cases.json').read_text())
 for seed,n,k,digest in cases:
  job=canon(workloads.make(seed,n,k))
  with tempfile.TemporaryDirectory() as td:
   scratch=Path(td);scratch.chmod(0o755);p=scratch/'job.json';p.write_text(job);p.chmod(0o644)
   r=subprocess.run([sys.executable,'-B','/work/compute.py',str(p)],cwd=td,user=65534,group=65534,extra_groups=(),preexec_fn=limits,capture_output=True,timeout=100,env={'PATH':'/usr/local/bin:/usr/bin:/bin','PYTHONDONTWRITEBYTECODE':'1','LC_ALL':'C.UTF-8','HOME':'/tmp'})
   if r.returncode:raise ValueError('worker exit '+str(r.returncode)+' n='+str(n)+' '+repr(r.stderr[-250:]))
   got=canon(json.loads(r.stdout))
  want=canon(semantics.evaluate(json.loads(job))) if n<=200 else None
  if want is not None and got!=want or hashlib.sha256(got.encode()).hexdigest()!=digest:raise ValueError(f'report differs from exact semantics, size={n}, kind={k}')
 print('All production reports correct within CPU budget')
if __name__=='__main__':main()
PY
cat > stress_pack.py <<'PY'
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
PY
python3 -m py_compile stress_pack.py stress_calibrate.py
python3 -u stress_pack.py > logs/stress-pack 2>&1