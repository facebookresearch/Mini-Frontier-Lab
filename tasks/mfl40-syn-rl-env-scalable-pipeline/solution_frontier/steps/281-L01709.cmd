cat > campaign_replay.py <<'PY'
"""Exact field-unit control, replay and acceptance rules. Numbers are signed integers throughout."""
import ctypes as C
from pathlib import Path
def bind(path):
    w=C.c_int64;fn=C.CDLL(str(path)).measurement;fn.argtypes=[C.POINTER(w),w]*3;fn.restype=w
    def cell(s,a,t,j,c):
        vs=[list(s)+[a],[t,j],c];args=[]
        for v in vs:args.extend([(w*len(v))(*v),len(v)])
        return int(fn(*args))
    return cell
def advance(states,configs,a,t,cell):
    nexts=[];cost=0
    for s,c in zip(states,configs):
        if cell(s,a,t,-1,c)==0:return None
        price=cell(s,a,t,-2,c)
        if price<0:return None
        cost+=price
        nexts.append([cell(s,a,t,j,c) for j in range(len(s))])
    return nexts,cost
def clips(states,checks,after):
    return all(lo<=states[u][j]<=hi for t,u,j,lo,hi in checks if t==after)
def accepts(book,commands,cell):
    menus=book['menus']
    if not isinstance(commands,list) or len(menus)!=len(commands) or any(type(a)!=int or a not in menu for a,menu in zip(commands,menus)):return False
    states=[u['initial'] for u in book['units']];cs=[u['config'] for u in book['units']]
    used=0
    if not clips(states,book['windows'],0):return False
    for t,a in enumerate(commands):
        nxt=advance(states,cs,a,t,cell)
        if nxt is None:return False
        states,price=nxt;used+=price
        if not clips(states,book['windows'],t+1) or used>book['budget']:return False
    return True
if __name__=='__main__':
    import json,sys
    book,plan=[json.loads(Path(n).read_bytes()) for n in sys.argv[1:]]
    ok=accepts(book,plan,bind(Path(__file__).with_name('libtwin.so')));print('valid' if ok else 'invalid');raise SystemExit(0 if ok else 1)
PY
cat > campaign_cases.py <<'PY'
"""Produce a feasible job by executing actual legal field campaigns on the published layout."""
import random
from layout import layout
from replay import advance
def build(seed,level,cell):
    l=layout(seed,level);units=l['units'];menus=l['menus'];g=random.Random(seed^8635081918267)
    assert 1<=len(units)<=3 and 3<=len(menus)<=18
    for u in units:assert 2<=len(u['initial'])<=24 and len(u['config'])<=128 and all(type(x)==int and abs(x)<=2**40 for x in u['initial']+u['config'])
    assert all(isinstance(m,list) and 1<=len(m)<=20 and len(set(m))==len(m) and all(type(x)==int and abs(x)<=2**30 for x in m) for m in menus)
    configs=[u['config'] for u in units]
    for attempt in range(12):
        st=[u['initial'] for u in units];trace=[st];cost=0;plan=[]
        for t,menu in enumerate(menus):
            moves=[]
            for a in menu:
                v=advance(st,configs,a,t,cell)
                if v is not None:moves.append((a,*v))
            if not moves:break
            active=[v for v in moves if v[0]!=0 and v[1]!=st]
            a,st,price=g.choice(active if active and g.randrange(5)!=0 else moves);trace.append(st);cost+=price;plan.append(a)
        if len(plan)==len(menus):break
    else:raise ValueError('no complete exercise for this layout')
    H=len(menus);checks=[]
    for t in sorted({H,max(1,H//2),max(1,(3*H)//4)}):
        for u,row in enumerate(trace[t]):
            ids=list(range(len(row)));g.shuffle(ids)
            ids.sort(key=lambda j:row[j]==units[u]['initial'][j])
            for j in ids[:max(1,(2*len(row)+2)//3) if t==H else max(1,len(row)//4)]:
                radius=0 if t==H or g.randrange(2)==0 else 1
                checks.append([t,u,j,row[j]-radius,row[j]+radius])
    return {'units':units,'menus':menus,'windows':checks,'budget':cost+g.randrange(1+max(0,min(5,cost//12)))}
PY
cat > campaign_solve.py <<'PY'
from pathlib import Path
import sys,json,functools,time
from replay import accepts,advance,clips,bind
from symengine import Model,sym
import z3 as Z
def symbolic(book,cell,source,exact=False):
    m=Model(source,exact);q=Z.Solver();q.set(timeout=19500 if not exact else 23500)
    X=[];states=[u['initial'] for u in book['units']];cost=0
    for t,menu in enumerate(book['menus']):
        a=Z.Int('command_'+str(t));X.append(a);q.add(Z.Or([a==v for v in menu]));ns=[]
        for u,(s,unit) in enumerate(zip(states,book['units'])):
            vector=list(s)+[a];cfg=unit['config']
            guard=m.measure(vector,[t,-1],cfg);fee=Z.simplify(m.measure(vector,[t,-2],cfg)+Z.IntVal(0))
            q.add(guard!=0,fee>=0);cost=cost+fee;row=[]
            for j in range(len(s)):
                v=Z.Int(f's_{t+1}_{u}_{j}');expr=m.measure(vector,[t,j],cfg)
                q.add(v==Z.simplify(expr+Z.IntVal(0)));row.append(v)
            ns.append(row)
        states=ns
        for after,u,j,lo,hi in book['windows']:
            if after==t+1:q.add(states[u][j]>=lo,states[u][j]<=hi)
    q.add(cost<=book['budget'])
    if q.check()==Z.sat:
        sol=q.model();v=[sol.eval(a,model_completion=True).as_long() for a in X]
        if accepts(book,v,cell):return v
def search(book,cell):
    initial=tuple(tuple(u['initial']) for u in book['units']);cfg=[u['config'] for u in book['units']]
    H=len(book['menus']);budget=book['budget'];checks=book['windows'];memo={};start=time.monotonic();count=0
    def dfs(t,s,used):
        nonlocal count
        if t==H:return []
        key=t,s
        if memo.get(key,budget+1)<=used:return None
        memo[key]=used;count+=1
        if count>125000 or count%128==0 and time.monotonic()-start>24:raise TimeoutError
        cand=[]
        for a in book['menus'][t]:
            nex=advance(s,cfg,a,t,cell)
            if nex is None:continue
            rows,cost=nex
            if used+cost>budget or not clips(rows,checks,t+1):continue
            dist=sum(max(0,l-rows[u][j],rows[u][j]-h)/(tt-t) for tt,u,j,l,h in checks if tt>t)
            cand.append((dist,cost,a,tuple(tuple(r) for r in rows)))
        for _,cost,a,nexts in sorted(cand):
            suffix=dfs(t+1,nexts,used+cost)
            if suffix is not None:return [a,*suffix]
        return None
    return dfs(0,initial,0)
def main():
    book=json.loads(Path(sys.argv[1]).read_bytes());cell=bind(Path('/work/libtwin.so'));source=Path(__file__).with_name('equations.py').read_text()
    v=symbolic(book,cell,source)
    if v is None:
        try:v=search(book,cell)
        except TimeoutError:pass
    if v is None:v=symbolic(book,cell,source,True)
    if v is None or not accepts(book,v,cell):raise ValueError('no plan found')
    print(json.dumps(v))
if __name__=='__main__':main()
PY
cat > campaign_verify.tpl <<'PY'
from pathlib import Path
import json,sys,os,subprocess,tempfile,time
D=Path(__file__).absolute().parent;sys.path.insert(0,str(D/'spec'))
from replay import bind,accepts
from exercise import build
SEEDS=__SEEDS__
MAX_LEVEL=__MAX_LEVEL__
def main(capture=False,extra=False):
    with tempfile.TemporaryDirectory() as d:
        so=Path(d)/'twin.so'
        subprocess.run(['cc','-O2','-std=c99','-shared','-fPIC',str(D/'spec/twin.c'),'-o',str(so)],check=True,timeout=30);cell=bind(so)
        seeds=[31651,144031,13086219231,2092666183415] if extra else SEEDS;distinct=set();idle=0;mx=0.
        for i,seed in enumerate(seeds):
            book=build(seed,1+i%MAX_LEVEL,cell)
            with tempfile.TemporaryDirectory() as q:
                tmp=Path(q);tmp.chmod(0o755);inp=tmp/'order.json';inp.write_text(json.dumps(book));inp.chmod(0o644);start=time.monotonic()
                z=subprocess.run([sys.executable,'-B','/work/plan.py',str(inp)],user=65534,group=65534,extra_groups=(),cwd=q,env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':q,'LC_ALL':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,timeout=100);mx=max(mx,time.monotonic()-start)
                if z.returncode:raise ValueError('planner failed '+repr(z.stderr[-450:]))
                v=json.loads(z.stdout)
            if not accepts(book,v,cell):raise ValueError('plan violates the public field contract')
            distinct.add(tuple(v));idle+=int(accepts(book,[0]*len(v),cell))
            if capture and i==0:
                Path('/capture/example.json').write_text(json.dumps(book,indent=1)+'\n');Path('/capture/example-plan.json').write_text(json.dumps(v)+'\n')
        if capture:Path('/capture/stats.json').write_text(json.dumps(dict(distinct=len(distinct),idle=idle,slowest=mx)))
    print('All field sequences satisfy the transition, checkpoints and budget')
if __name__=='__main__':main()
PY
cat > campaign_pack.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,random,json,os,tempfile,re,shutil,sys,subprocess,traceback,hashlib
from pack import R,write,dg,sections,TOML,TEST
from sample import read
from modwrite import code
from synthc import translate
D=R/'campaign';D.mkdir(exist_ok=True)
def make(f):
 n=f.stem;w=D/n;w.mkdir(exist_ok=True);dest=R/'cand'/n
 if dest.exists():return
 try:
  sc=sections(f.read_text());m=code(sc['CONTRACT'],'measure');l=code(sc['PROFILE'],'layout');s=sc['OVERVIEW'];assert m and l and len(s)>120
  c=translate(m)
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='campaign-') as tmp:
   t=Path(tmp);d=t/'p';pub=d/'environment/work';test=d/'tests';sp=test/'spec';cap=t/'cap';cap.mkdir()
   for loc in (pub,sp):
    for k,text in [('twin.c',c),('layout.py',l),('exercise.py',(R/'campaign_cases.py').read_text()),('replay.py',(R/'campaign_replay.py').read_text())]:write(loc/k,text)
   for k,text in [('plan.py',(R/'campaign_solve.py').read_text()),('symengine.py',(R/'symengine.py').read_text()),('equations.py',m)]:write(pub/k,text);write(d/'solution'/k,text)
   write(d/'solution/solve.sh','#!/bin/bash\nset -euo pipefail\ninstall -m 0644 /solution/{plan.py,equations.py,symengine.py} /work/\n',0o755)
   write(d/'environment/Dockerfile',(R/'build-synth/Dockerfile').read_text()+'WORKDIR /work\nCOPY work/ /work/\nRUN cc -O2 -std=c99 -shared -fPIC /work/twin.c -o /work/libtwin.so\n')
   rng=random.Random(int(hashlib.sha256(n.encode()).hexdigest()[:13],16));seeds=[rng.randrange(1<<61) for _ in range(7)]
   write(test/'test.sh',TEST,0o755);write(d/'task.toml',TOML.replace('__CATEGORY__','software-engineering'))
   for level in (4,2):
    write(test/'verify.py',(R/'campaign_verify.tpl').read_text().replace('__SEEDS__',repr(seeds)).replace('__MAX_LEVEL__',str(level)))
    name='ctrl-'+os.urandom(5).hex();q=['docker','run','--rm','--name',name,'--network','none','--read-only','--cpus','1.2','--memory','2g','--pids-limit','96','--tmpfs','/tmp:rw,exec,size=150m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(pub)+':/work:rw','-v',str(test)+':/tests:ro','-v',str(cap)+':/capture:rw','lab-synth','bash','-c',"""set -eu
cc -O2 -std=c99 -fPIC -shared /work/twin.c -o /work/libtwin.so
python3 -B -c "import sys;sys.path.insert(0,'/tests');import verify;verify.main(capture=True);verify.main(extra=True)"
"""]
    try:r=subprocess.run(q,capture_output=True,timeout=115)
    except subprocess.TimeoutExpired:
     subprocess.run(['docker','rm','-f',name],capture_output=True)
     if level==4:continue
     raise ValueError('construction/solution exceeded 115 sec on reduced profile')
    if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-1000:])
    met=read(cap/'stats.json')
    if met.get('slowest',100)<23:break
   else:raise ValueError('insufficient CPU margin')
   assert met.get('distinct',0)>=4 and met.get('idle',9)<=1,'insufficient action diversity'
   for k in ['libtwin.so','plan.py','symengine.py','equations.py']:(pub/k).unlink()
   for k in cap.glob('example*.json'):shutil.copyfile(k,pub/k.name)
   doc=s.strip()+'''\n\nImplement **/work/plan.py**. The operator runs `python3 /work/plan.py ORDER.json` with an absolute filename, from a separate working directory as an ordinary user. Print one JSON array of integer command codes to stdout and exit 0 within 100 seconds per order. Python 3.12, a C compiler and z3-solver==5.3.2.0 are available. All units execute the same command at a tick. Choose one of the offered codes at each tick, in menu order by time; any feasible sequence is accepted.

ORDER.json contains units (each has an integer config vector and initial state vector), menus (one list of available commands per tick), windows (rows [after,unit,slot,low,high]) and budget (total allowed cost across all units and ticks). All indexes are zero-based. A window is tested on the specified unit state after exactly 'after' commands; both limits are inclusive. The starting state is time zero. Cost accumulates over all units and must not exceed budget. The problem promises at least one feasible command sequence, not a unique or cheapest one.

The exact transition is measurement in **/work/twin.c**, also built as **/work/libtwin.so**. Its first vector is the old state followed by the command. Its second vector is [tick,selector], and its third vector is that unit's config. Selector -1 must return nonzero (legal); -2 gives the nonnegative step cost (a negative cost is not a valid move). Selector j >= 0 returns new state slot j. All slots update simultaneously from the same old state. **/work/replay.py** defines the complete acceptance predicate and native binding. To check a plan locally run `python3 /work/replay.py ORDER.json PLAN.json`. The program need not use any particular algorithm.

'''+f'The supported workload is the set of successful **build(seed,level,cell)** constructions in **/work/exercise.py** with **/work/layout.py**, the native cell function from replay.bind, nonnegative 63-bit seeds and levels 1 through {level}. Only the order is passed to the command. **/work/example.json** and **/work/example-plan.json** are one worked order and feasible campaign.\n'
   write(d/'instruction.md',doc);os.rename(d,dest);h=dg(dest)
   write(R/'stats'/(n+'.json'),json.dumps(dict(fam='campaign',hash=h,level=level,**met)));write(R/'probe'/(n+'.json'),json.dumps(dict(hash=h,ok=True,n=4,kind='fresh private native replay of shared action schedules')))
   (w/'error').unlink(missing_ok=True);print(time.strftime('%H:%M:%S'),'campaign',n,met,flush=True)
 except Exception as e:write(w/'error',traceback.format_exc()[-1900:]);print('campaign reject',n,str(e).replace('\n',' ')[-160:],flush=True)
def main():
 seen=set();pend={}
 with ThreadPoolExecutor(8) as ex:
  while not (R/'CAMPAIGN_STOP').exists():
   pend={k:v for k,v in pend.items() if not v.done()}
   for p in (R/'raw').glob('*.txt'):
    if len(pend)>=8:break
    n=p.stem;key=n,p.stat().st_mtime_ns
    if n in pend or key in seen or (R/'cand'/n).exists() or read(R/'work'/(n+'.info')).get('fam')!='campaign':continue
    seen.add(key);pend[n]=ex.submit(make,p)
   time.sleep(3)
if __name__=='__main__':main()
PY
python3 -m py_compile campaign_pack.py campaign_replay.py campaign_cases.py campaign_solve.py
python3 -u campaign_pack.py > logs/campaign-pack 2>&1