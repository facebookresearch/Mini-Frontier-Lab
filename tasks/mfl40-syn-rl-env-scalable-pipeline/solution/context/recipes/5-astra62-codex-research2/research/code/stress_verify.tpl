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
