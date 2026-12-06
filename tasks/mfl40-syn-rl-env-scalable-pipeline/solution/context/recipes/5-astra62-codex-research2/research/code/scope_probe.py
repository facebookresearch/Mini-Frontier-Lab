from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import random,time,os,subprocess,json,tempfile,shutil
from pack import R,write,dg
from sample import read
D=R/'scope';D.mkdir(exist_ok=True)
def check(n,st):
 p=R/'cand'/n;h=st['hash'];f=st['fam'];pub=p/'environment/work';sf=D/(n+'.json')
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   q=Path(td)/'work';shutil.copytree(pub,q)
   if f=='synth':shutil.copy2(p/'tests/spec/profiles.py',q/'profiles.py')
   target='twin' if f in ('campaign','campaign-long') else 'readback'
   cmd=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','1g','--pids-limit','45','--tmpfs','/tmp:rw,exec,size=120m','-v',str(q)+':/work:rw','-v',str(R/'scope_in.py')+':/scope.py:ro','-e','PYTHONDONTWRITEBYTECODE=1','-e','FAM='+f,'-e','LEV='+str(st.get('level',4)),'-e','SEED='+str(int(h[:13],16)^442913),'lab-synth','bash','-c','set -eu\ncc -O2 -std=c99 -shared -fPIC /work/'+target+'.c -o /work/lib'+target+'.so\npython3 -B /scope.py']
   r=subprocess.run(cmd,capture_output=True,timeout=55);assert r.returncode==0,r.stderr[-280:];o=json.loads(r.stdout)
  if dg(p)!=h:return
  o.update(hash=h,task=n,family=f,ok=True if o['state']=='checked' and o['tested']>=4 else False if o['state']=='reproducible_profile_error' else None);write(sf,json.dumps(o));print(time.strftime('%H:%M:%S'),n,o['state'],o['tested'],o.get('error','')[:90],flush=True)
 except Exception as e:print('scope inquiry unavailable',n,str(e)[:100],flush=True)
def main():
 pd={};seen=set();rng=random.Random(2021)
 with ThreadPoolExecutor(6) as ex:
  while not (R/'SCOPE_STOP').exists():
   pd={k:v for k,v in pd.items() if not v.done()};opts=[]
   for z in (R/'stats').glob('*.json'):
    n=z.stem;st=read(z);h=st.get('hash');f=st.get('fam')
    if f not in ('coupled','scan','synth','campaign','campaign-long') or not h or not (R/'cand'/n).is_dir() or n in pd or (n,h) in seen or read(D/z.name).get('hash')==h:continue
    opts.append((4*(Path('/app/output/tasks')/n).is_dir()+1.5*(f in ('coupled','campaign-long'))+rng.random(),n,st))
   for _,n,st in sorted(opts,reverse=True)[:max(0,6-len(pd))]:seen.add((n,st['hash']));pd[n]=ex.submit(check,n,st)
   time.sleep(4)
if __name__=='__main__':main()
