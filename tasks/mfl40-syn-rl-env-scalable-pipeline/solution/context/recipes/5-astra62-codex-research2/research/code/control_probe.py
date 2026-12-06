from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sample import read
from pack import R,write
import random,os,time,json,subprocess,tempfile,shutil
D=R/'control-probe';D.mkdir(exist_ok=True)
def run(n,st):
 p=R/'cand'/n;pub=p/'environment/work';h=st['hash']
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   t=Path(td)/'work';shutil.copytree(pub,t)
   cmd=['docker','run','--rm','--read-only','--network','none','--cpus','1','--memory','1g','--pids-limit','64','--tmpfs','/tmp:rw,exec,size=125m','-e','PYTHONDONTWRITEBYTECODE=1','-e','MAX_LEVEL='+str(st['level']),'-v',str(t)+':/work:rw','-v',str(R/'campaign_baseline.py')+':/baseline.py:ro','lab-synth','bash','-c','set -eu\ncc -O2 -std=c99 -shared -fPIC /work/twin.c -o /work/libtwin.so\npython3 -B /baseline.py']
   r=subprocess.run(cmd,capture_output=True,timeout=60);assert r.returncode==0,r.stderr.decode(errors='replace')[-350:];j=json.loads(r.stdout);x=sum(v['found'] for v in j);write(D/(n+'.json'),json.dumps(dict(hash=h,solved=x,total=len(j),records=j)))
   print(time.strftime('%H:%M:%S'),n,'DFS',x,'/',len(j),flush=True)
 except Exception as e:print('baseline fail',n,str(e)[:150],flush=True)
def main():
 seen=set();pd={}
 with ThreadPoolExecutor(4) as ex:
  while not (R/'CTRLBASE_STOP').exists():
   pd={k:f for k,f in pd.items() if not f.done()}
   for f in (R/'stats').glob('*.json'):
    if len(pd)>=4:break
    q=read(f);h=q.get('hash');n=f.stem
    if q.get('fam')!='campaign' or not h or (n,h) in seen or n in pd or read(D/f.name).get('hash')==h:continue
    seen.add((n,h));pd[n]=ex.submit(run,n,q)
   time.sleep(5)
if __name__=='__main__':main()
