cd /tmp/lab && cat > control_long.py <<'PY'
"""Qualify longer shared-action maintenance schedules against bounded concrete search and a C-derived SMT planner."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,random,re,json,os,sys,shutil,tempfile,subprocess,hashlib,traceback
from pack import R,dg,write
from sample import read
D=R/'long-campaign';D.mkdir(exist_ok=True)
def run(n,st):
 p=R/'cand'/n;w=D/n;w.mkdir(exist_ok=True);nm=n+'-shift-plan';dest=R/'cand'/nm
 if dest.is_dir():return
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='shift-') as td:
   t=Path(td);d=t/'stage';shutil.copytree(p,d);pub=d/'environment/work';test=d/'tests';sp=test/'spec';out=t/'out';out.mkdir()
   ex=(pub/'exercise.py').read_text().replace('    configs=[',"""    # A complete shift repeats the layout's offer cycle as the time-dependent machine state continues.
    cycle=menus
    total=min(26,max(14,len(cycle)*2+level-1))
    menus=[list(cycle[t%len(cycle)]) for t in range(total)]
    configs=[""")
   for loc in (pub,sp):write(loc/'exercise.py',ex)
   work=(R/'campaign_solve.py').read_text();work=re.sub(r'(?m)^from symengine import .*\n','',work).replace("Path(__file__).with_name('equations.py').read_text()","c_equations('/work/twin.c')")
   # A concrete command collapses action-dispatch branches while preserving dependencies on symbolic prior state.
   extra='''def per_command(book,cell,source):
    m=Model(source,False);s=Z.Solver();s.set(timeout=18500);xs=[];rows=[v["initial"] for v in book["units"]];budget=0
    for t,menu in enumerate(book["menus"]):
        take=Z.Int("u"+str(t));xs.append(take);s.add(Z.Or([take==a for a in menu]));nr=[]
        for u,(state,unit) in enumerate(zip(rows,book["units"])):
            cfg=unit["config"];old=state;after=[Z.Int(f"r{t+1}_{u}_{j}") for j in range(len(old))];price=Z.Int(f"cost{t}_{u}");s.add(price>=0);budget+=price
            for a in menu:
                vec=list(old)+[a];guard=numeric(m.measure(vec,[t,-1],cfg));fee=numeric(m.measure(vec,[t,-2],cfg))
                effects=[guard!=0,price==fee]
                for j,dst in enumerate(after):effects.append(dst==numeric(m.measure(vec,[t,j],cfg)))
                s.add(Z.Implies(take==a,Z.And(*effects)))
            nr.append(after)
        rows=nr
        for at,u,k,lo,hi in book["windows"]:
            if at==t+1:s.add(rows[u][k]>=lo,rows[u][k]<=hi)
    s.add(budget<=book["budget"])
    if s.check()==Z.sat:
        sol=s.model();v=[sol.eval(k,model_completion=True).as_long() for k in xs]
        if accepts(book,v,cell):return v
'''
   work=work.replace('def main():',extra+'\ndef main():')
   work=work.replace('if v is None:v=symbolic(book,cell,source,True)','if v is None:\n        try:v=per_command(book,cell,source)\n        except (ValueError,TypeError,IndexError,Z.Z3Exception):pass\n    if v is None:v=symbolic(book,cell,source,True)')
   prog=(R/'symengine.py').read_text()+'\n'+(R/'c_reading.py').read_text()+'\n'+work;compile(prog,nm,'exec')
   for q in (d/'solution').glob('*.py'):q.unlink()
   write(d/'solution/plan.py',prog);write(pub/'plan.py',prog);write(d/'solution/solve.sh','#!/bin/bash\nset -euo pipefail\ninstall -m 0644 /solution/plan.py /work/plan.py\n',0o755)
   f=d/'environment/Dockerfile';write(f,f.read_text().replace('WORKDIR /work\n','RUN pip install --no-cache-dir pycparser==3.12\nWORKDIR /work\n'))
   rng=random.Random(int(hashlib.sha256((n+'shift-v2').encode()).hexdigest()[:15],16));seeds=[rng.randrange(1<<61) for _ in range(7)];level=st['level'];v=(R/'campaign_verify.tpl').read_text().replace('__SEEDS__',repr(seeds)).replace('__MAX_LEVEL__',str(level));write(test/'verify.py',v)
   cid='horizon-'+os.urandom(5).hex()
   cmd=['docker','run','--rm','--name',cid,'--network','none','--read-only','--cpus','1.2','--memory','2g','--pids-limit','96','--tmpfs','/tmp:rw,exec,size=145m','-e','PYTHONDONTWRITEBYTECODE=1','-e','MAX_LEVEL='+str(level),'-e','CTRL_TRIALS=7','-e','NODE_CAP=35000','-e','CPU_CAP=4.5','-e','CTRL_SEED='+str(rng.randrange(1<<55)),'-v',str(pub)+':/work:rw','-v',str(test)+':/tests:ro','-v',str(out)+':/capture:rw','-v',str(R/'campaign_baseline.py')+':/baseline.py:ro','lab-cparse','bash','-c',"""set -eu
cc -O2 -std=c99 -fPIC -shared /work/twin.c -o /work/libtwin.so
python3 -B /baseline.py > /capture/dfs.json
python3 -B -c "import json; x=json.load(open('/capture/dfs.json'));assert sum(not r['found'] for r in x)>=2, 'chronological search too easy on fresh shift orders'"
python3 -B -c "import sys;sys.path.insert(0,'/tests');import verify;verify.main(capture=True);verify.main(extra=True)"
"""]
   try:r=subprocess.run(cmd,capture_output=True,timeout=270)
   except subprocess.TimeoutExpired:subprocess.run(['docker','rm','-f',cid],capture_output=True);raise ValueError('solver did not reliably finish expanded workload within construction limit')
   if (out/'dfs.json').is_file():shutil.copyfile(out/'dfs.json',w/'exploration.json')
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-950:])
   met=read(out/'stats.json');dfs=read(out/'dfs.json');assert met['distinct']>=5 and met['idle']<=1 and met['slowest']<25
   for f in out.glob('example*.json'):shutil.copyfile(f,pub/f.name)
   for fn in ['plan.py','libtwin.so']:(pub/fn).unlink()
   text=(d/'instruction.md').read_text();text=text.replace('in menu order by time','with the array ordered by tick');text+='\nThe requested plan covers an entire operating shift. The menu cycle repeats as specified in /work/exercise.py; tick indices and machine states continue across cycle boundaries without resetting. Python also includes pycparser==3.12. You may install readable local helper modules if useful.\n';write(d/'instruction.md',text)
   os.rename(d,dest);h=dg(dest);st2=dict(fam='campaign-long',core=n,hash=h,level=level,dfs_failed=sum(not v['found'] for v in dfs),dfs_orders=len(dfs),**met,c_source_solver=True)
   write(R/'stats'/(nm+'.json'),json.dumps(st2));write(R/'work'/(nm+'.info'),json.dumps(dict(fam='campaign-long',core=n,slug=nm,idea=read(R/'work'/(n+'.info')).get('idea',n))))
   write(R/'probe'/(nm+'.json'),json.dumps(dict(hash=h,ok=True,n=4,kind='SMT from public C versus native shift replay and independent concrete search control',fresh_dfs_misses=st2['dfs_failed'])))
   print(time.strftime('%H:%M:%S'),'shift',nm,st2,flush=True)
 except Exception as e:write(w/'error',traceback.format_exc()[-1750:]);print('shift withheld',n,str(e).replace('\n',' ')[-150:],flush=True)
def main():
 seen=set();pd={};rng=random.Random(9772)
 with ThreadPoolExecutor(6) as ex:
  while not (R/'LONGPLAN_STOP').exists():
   pd={n:f for n,f in pd.items() if not f.done()};q=[]
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f);h=st.get('hash');bl=read(R/'control-probe'/f.name)
    if st.get('fam')!='campaign' or not bl or (n,h) in seen or n in pd or (R/'cand'/(n+'-shift-plan')).is_dir():continue
    q.append((rng.random()+.4*(bl['solved']<7)+.1*(st['slowest']<5),n,st))
   for _,n,st in sorted(q,reverse=True)[:max(0,6-len(pd))]:seen.add((n,st['hash']));pd[n]=ex.submit(run,n,st)
   time.sleep(4)
if __name__=='__main__':main()
PY
python3 -u control_long.py > logs/long-plan 2>&1