cd /tmp/lab && cat > campaign_baseline.py <<'PY'
"""Uninformed chronological DFS with feasibility/cost/checkpoint pruning, on actual public cell transitions."""
from pathlib import Path
import os,sys,time,random,json
sys.path.insert(0,'/work');from replay import bind,advance,clips,accepts
from exercise import build
def search(book,cell,cap=7000,seconds=2.0):
    b=book['budget'];windows=book['windows'];menu=book['menus'];cfg=[x['config'] for x in book['units']];seen={};calls=0;start=time.process_time()
    def dfs(t,st,cost):
        nonlocal calls
        if t==len(menu):return []
        key=t,tuple(tuple(row) for row in st)
        if seen.get(key,b+1)<=cost:return None
        seen[key]=cost
        for a in menu[t]:
            calls+=1
            if calls>cap or calls%32==0 and time.process_time()-start>seconds:raise TimeoutError
            nex=advance(st,cfg,a,t,cell)
            if nex is None:continue
            rows,fee=nex
            if fee+cost>b or not clips(rows,windows,t+1):continue
            path=dfs(t+1,rows,cost+fee)
            if path is not None:return [a,*path]
        return None
    try:ans=dfs(0,[u['initial'] for u in book['units']],0);ok=ans is not None and accepts(book,ans,cell)
    except TimeoutError:ok=False
    return {'found':ok,'calls':calls,'cpu':round(time.process_time()-start,4)}
def main():
    cell=bind('/work/libtwin.so');levels=int(os.environ.get('MAX_LEVEL','4'));seed=int(os.environ.get('CTRL_SEED','412414124'));g=random.Random(seed);out=[]
    for i in range(int(os.environ.get('CTRL_TRIALS','7'))):
        n=g.randrange(1<<60);book=build(n,1+i%levels,cell);j=search(book,cell);j.update(seed=n,level=1+i%levels,horizon=len(book['menus']));out.append(j)
    print(json.dumps(out))
if __name__=='__main__':main()
PY
cat > control_probe.py <<'PY'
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
PY
python3 -u control_probe.py > logs/control-baselines 2>&1