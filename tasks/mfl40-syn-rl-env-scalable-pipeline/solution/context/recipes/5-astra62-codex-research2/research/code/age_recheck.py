"""Repeat the official offline admission on a delayed stratified sample and time-sensitive calculations."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,random,re,os,sys,shutil,subprocess,json,hashlib
from pack import R,dg,write
from sample import read
D=R/'aged';D.mkdir(exist_ok=True);B=R/'age-batches';B.mkdir(exist_ok=True)
def run(group):
 b=B/str(time.time_ns());(b/'tasks').mkdir(parents=True);keys={}
 for _,n,h in group:
  p=R/'cand'/n;d=b/'tasks'/n
  try:shutil.copytree(p,d)
  except (FileNotFoundError,FileExistsError):continue
  if dg(d)!=h:shutil.rmtree(d);continue
  keys[n]=h
 if not keys:return
 write(b/'names','\n'.join(keys)+'\n')
 with (b/'run.log').open('w') as log:subprocess.run(['bash','/app/harness/check_tasks.sh',str(b/'tasks'),str(b/'names'),str(len(keys))],stdout=log,stderr=log)
 for n,h in keys.items():
  j=read(b/'check_results'/n/'task.json')
  if not j or j.get('task_sha256')!=h:continue
  good=j.get('admitted') and j.get('oracle')==[1,1] and j.get('nop')==[0,0] and j.get('regrade')==[1] and j.get('probes',{}).get('touch')==0
  write(D/(n+'.json'),json.dumps(dict(hash=h,ok=bool(good),oracle=j.get('oracle'),nop=j.get('nop'),regrade=j.get('regrade'),touch=j.get('probes'),errors=j.get('errors'),batch=b.name)))
  print(time.strftime('%H:%M:%S'),'delayed',n,bool(good),flush=True)
 shutil.rmtree(b/'tasks',ignore_errors=True)
def main():
 seen=set();pd=set();rng=random.Random(319)
 with ThreadPoolExecutor(2) as ex:
  while not (R/'AGE_STOP').exists():
   pd={f for f in pd if not f.done()}
   if len(pd)>=2:time.sleep(7);continue
   candidates=[]
   for f in (R/'adm').glob('*.json'):
    n=f.stem;ad=read(f);h=ad.get('hash');st=read(R/'stats'/f.name);p=R/'cand'/n
    if not h or not ad.get('ok') or st.get('hash')!=h or time.time()-f.stat().st_mtime<900 or (n,h) in seen or read(D/f.name).get('hash')==h or not p.is_dir():continue
    out=(Path('/app/output/tasks')/n).is_dir();fam=st.get('fam')
    if not out or len(list(D.glob('*.json')))>=150:continue
    try:
     q=(p/'solution/portable.py') if (p/'solution/portable.py').is_file() else (p/'solution/solve.sh')
     timing=bool(re.search(r'\b(?:time\.time\(|datetime\.now\(|date\.today\(|ZipFile\(|writestr\(|uuid4\(|os\.urandom\(|random\.shuffle\(|time\.localtime\()',q.read_text(errors='replace')))
    except:timing=False
    if not timing and int(h[:4],16)%7:continue
    candidates.append((rng.random()+3*timing+.5*(fam in ('archive','manual','repo')),n,h))
   a=sorted(candidates,reverse=True)[:4]
   if a:seen.update((n,h) for _,n,h in a);pd.add(ex.submit(run,a))
   time.sleep(5)
if __name__=='__main__':main()
