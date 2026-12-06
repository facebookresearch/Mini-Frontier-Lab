cat > scan_book.py <<'PY'
"""Public acquisition schema and readout law for an integrating field logger."""
import sqlite3
DDL="""
CREATE TABLE config_word(slot INTEGER PRIMARY KEY,value INTEGER NOT NULL);
CREATE TABLE adjustment(slot INTEGER PRIMARY KEY,lo INTEGER NOT NULL,hi INTEGER NOT NULL);
CREATE TABLE pulse(id INTEGER PRIMARY KEY);
CREATE TABLE pulse_word(pulse_id INTEGER NOT NULL,slot INTEGER NOT NULL,value INTEGER NOT NULL,PRIMARY KEY(pulse_id,slot));
CREATE TABLE readout(id INTEGER PRIMARY KEY,kind TEXT NOT NULL,bias INTEGER NOT NULL,quantum INTEGER NOT NULL,observed INTEGER NOT NULL);
CREATE TABLE tap(readout_id INTEGER NOT NULL,ord INTEGER NOT NULL,pulse_id INTEGER NOT NULL,gain INTEGER NOT NULL,PRIMARY KEY(readout_id,ord));
"""
def weighted_counter(kind,bias,quantum,links,values,larger=max,smaller=min,divide=lambda a,b:a//b):
    series=[g*values[p] for p,g in links]
    if kind=='integral':v=sum(series)
    elif kind=='peak':v=series[0];v=_fold(larger,v,series[1:])
    elif kind=='excursion':v=_fold(larger,series[0],series[1:])-_fold(smaller,series[0],series[1:])
    elif kind=='edges':
        v=0;last=0
        for p,g in links:
            v+=g*(values[p]-last);last=values[p]
    elif kind=='hold':
        v=series[0]
        for z in series[1:]:v=larger(z,v-quantum)
    else:raise ValueError(kind)
    return divide(bias+v,quantum)
def _fold(f,a,xs):
    for x in xs:a=f(a,x)
    return a
def load(path):
    db=sqlite3.connect(path)
    try:
        c=[r[0] for r in db.execute('select value from config_word order by slot')]
        b=list(db.execute('select lo,hi from adjustment order by slot'))
        p={k:[] for k, in db.execute('select id from pulse')}
        for k,_,v in db.execute('select pulse_id,slot,value from pulse_word order by pulse_id,slot'):p[k].append(v)
        taps={k:[] for k, in db.execute('select id from readout')}
        for k,_,q,g in db.execute('select readout_id,ord,pulse_id,gain from tap order by readout_id,ord'):taps[k].append((q,g))
        groups=[(k,kind,bias,div,taps[k],obs) for k,kind,bias,div,obs in db.execute('select id,kind,bias,quantum,observed from readout order by id')]
        return c,b,p,groups
    finally:db.close()
def check(input_path,output_path,reading):
    c,b,p,groups=load(input_path)
    db=sqlite3.connect(output_path)
    try:a=list(db.execute('select slot,value from trim order by slot'));v=list(db.execute('select pulse_id,value from predicted order by pulse_id'))
    finally:db.close()
    if any(type(z)!=int for row in a+v for z in row) or [k for k,_ in a]!=list(range(len(b))) or [k for k,_ in v]!=sorted(p):return False
    x=[z for _,z in a]
    if not all(lo<=val<=hi for val,(lo,hi) in zip(x,b)):return False
    values={k:reading(x,q,c) for k,q in p.items()}
    return dict(v)==values and all(weighted_counter(kind,bias,div,links,values)==obs for _,kind,bias,div,links,obs in groups)
PY
cat > scan_profile.py <<'PY'
"""Build a field database from the published device exercise and a scan itinerary."""
import random,sqlite3
from scan_book import weighted_counter,DDL
import profiles
def build(path,seed,level,reading):
    data=profiles.make(seed,level);c,lo,hi,planted,pulses=[data[k] for k in ('config','lo','hi','planted','probes')]
    g=random.Random(seed^0x91e3aa4f);ids=g.sample(range(27,8027),len(pulses));values={k:reading(planted,q,c) for k,q in zip(ids,pulses)}
    db=sqlite3.connect(path);db.executescript(DDL)
    db.executemany('insert into config_word values(?,?)',enumerate(c));db.executemany('insert into adjustment values(?,?,?)',((i,l,h) for i,(l,h) in enumerate(zip(lo,hi))))
    db.executemany('insert into pulse values(?)',((x,) for x in ids));db.executemany('insert into pulse_word values(?,?,?)',((k,i,v) for k,q in zip(ids,pulses) for i,v in enumerate(q)))
    # The calibration sweep visits some pulses in isolation, the rest through coupled channels.
    prev=None
    for i,k in enumerate(ids):
        if i%5 in (0,3) or prev is None:links=[(k,1)]
        else:links=[(prev,g.choice([-2,-1,1,2])),(k,1)]
        kind='integral';bias=g.randrange(-8,9);div=1
        record(db,2*i+1,kind,bias,div,links,values)
        prev=k
    for i in range(min(len(ids),36)):
        kind=['peak','excursion','edges','hold','integral'][i%5];div=g.randrange(1,7);bias=g.randrange(-12,13)
        links=[(k,g.choice([-2,-1,1,2,3])) for k in g.sample(ids,min(len(ids),2+i%4))]
        record(db,2*i+2,kind,bias,div,links,values)
    db.commit();db.close();return planted,values
def record(db,k,kind,bias,div,links,values):
    val=weighted_counter(kind,bias,div,links,values)
    db.execute('insert into readout values(?,?,?,?,?)',(k,kind,bias,div,val));db.executemany('insert into tap values(?,?,?,?)',((k,i,q,g) for i,(q,g) in enumerate(links)))
PY
cat > scan_solution.py <<'PY'
import sqlite3,sys
from pathlib import Path
from scan_book import load,weighted_counter
from readback import reading
from symengine import Model,sym,choose
import z3
def recover(inp,out):
    c,b,p,groups=load(inp)
    # Reconstruct individual readings from the logger's unit-gain integral path when available.
    # Other admissible counter sets are handled by direct exact constraints.
    known={}
    for it in range(len(p)+1):
        changed=False
        for _,mode,bias,div,links,v in groups:
            if mode not in ('integral','edges') or div!=1:continue
            coef={}
            for i,(j,w) in enumerate(links):
                coef[j]=coef.get(j,0)+w
                if mode=='edges' and i:coef[links[i-1][0]]=coef.get(links[i-1][0],0)-w
            missing=[(k,g) for k,g in coef.items() if k not in known and g]
            if len(missing)==1:
                k,g=missing[0];num=v-bias-sum(w*known[t] for t,w in coef.items() if t in known)
                if num%g==0:known[k]=num//g;changed=True
        if not changed:break
    for exact in [False,True]:
        m=Model(Path(__file__).with_name('equations.py').read_text(),exact);s=z3.Solver()
        x=[z3.Int('x'+str(i)) for i in range(len(b))]
        for a,(l,h) in zip(x,b):s.add(a>=l,a<=h)
        vs={k:m.measure(x,q,c) for k,q in p.items()}
        for k,val in known.items():s.add(vs[k]==val)
        for _,kind,bias,div,links,val in groups:
            if all(k in known for k,w in links):continue
            e=weighted_counter(kind,bias,div,links,vs,lambda a,b:choose(a>b,a,b),lambda a,b:choose(a<b,a,b),lambda a,b:a/b if sym(a) else a//b)
            s.add(e==val)
        if s.check()!=z3.sat:continue
        model=s.model();xx=[model.eval(y,model_completion=True).as_long() for y in x];vv={k:reading(xx,q,c) for k,q in p.items()}
        if not all(weighted_counter(kind,bias,div,links,vv)==val for _,kind,bias,div,links,val in groups):continue
        db=sqlite3.connect(out);db.executescript('CREATE TABLE trim(slot INTEGER PRIMARY KEY,value INTEGER); CREATE TABLE predicted(pulse_id INTEGER PRIMARY KEY,value INTEGER);')
        db.executemany('insert into trim values(?,?)',enumerate(xx));db.executemany('insert into predicted values(?,?)',vv.items());db.commit();db.close();return
    raise ValueError('no calibration proved')
if __name__=='__main__':recover(*sys.argv[1:])
PY
cat > scan_verify.tpl <<'PY'
from pathlib import Path
import sys,ctypes as C,subprocess,tempfile,os,sqlite3,hashlib,json,time
D=Path(__file__).absolute().parent;sys.path.insert(0,str(D/'spec'))
from scan_profile import build
from scan_book import check
SEEDS=__SEEDS__
def main(capture=False,extra=False):
    with tempfile.TemporaryDirectory() as t:
        path=Path(t);lib=path/'lab.so';subprocess.run(['cc','-O2','-shared','-fPIC','-std=c99',str(D/'spec/readback.c'),'-o',str(lib)],check=True,timeout=30)
        w=C.c_int64;fn=C.CDLL(str(lib)).measurement;fn.argtypes=[C.POINTER(w),w]*3;fn.restype=w
        def read(x,q,c):
            a=[]
            for v in [x,q,c]:a+=[(w*len(v))(*v),len(v)]
            return int(fn(*a))
        seq=[6593003491456,17216004321,52869833368] if extra else SEEDS;seen=set();slow=0.
        for i,seed in enumerate(seq):
            with tempfile.TemporaryDirectory() as td:
                folder=Path(td);os.chown(folder,65534,65534);inp=folder/'readings.sqlite';out=folder/'calibration.sqlite'
                planted,values=build(str(inp),seed,1+i%4,read);inp.chmod(0o644);seen.add(tuple(values.values()))
                tick=time.monotonic();r=subprocess.run([sys.executable,'-B','/work/commission.py',str(inp),str(out)],cwd=td,user=65534,group=65534,extra_groups=(),capture_output=True,timeout=90,env={'LC_ALL':'C.UTF-8','PATH':'/usr/local/bin:/usr/bin:/bin','HOME':td,'PYTHONDONTWRITEBYTECODE':'1'});slow=max(slow,time.monotonic()-tick)
                if r.returncode or not out.is_file() or not check(inp,out,read):raise ValueError('calibration failed to replay for case '+str(i)+' '+repr(r.stderr[-350:]))
                if capture and i==0:
                    import shutil
                    shutil.copyfile(inp,'/capture/example.sqlite');shutil.copyfile(out,'/capture/example-calibration.sqlite')
        if capture:Path('/capture/summary.json').write_text(json.dumps(dict(distinct=len(seen),slowest=slow)))
    print('Every counter and pulse replay matched')
if __name__=='__main__':main()
PY
cat > scan_lane.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile,shutil,re,time,random,subprocess,sys,os,traceback,json
from pack import R,dg,write,TOML,TEST
from sample import read
D=R/'scan';D.mkdir(exist_ok=True)
def run(n,st):
 p=R/'cand'/n;nm=n+'-commission';dest=R/'cand'/nm;w=D/n;w.mkdir(exist_ok=True)
 if dest.exists():return
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='scan-') as td:
   t=Path(td);d=t/'task';pub=d/'environment/work';test=d/'tests';sp=test/'spec';cap=t/'capture';cap.mkdir()
   for f,s in [('readback.c',p/'environment/work/readback.c'),('profiles.py',p/'tests/spec/profiles.py'),('scan_book.py',R/'scan_book.py'),('scan_profile.py',R/'scan_profile.py')]:
    for loc in (pub,sp):write(loc/f,s.read_text())
   write(pub/'readback.py',(p/'environment/work/readback.py').read_text())
   for f,s in [('commission.py',R/'scan_solution.py'),('symengine.py',p/'solution/symengine.py'),('equations.py',p/'solution/equations.py')]:
    write(d/'solution'/f,s.read_text());write(pub/f,s.read_text())
   write(d/'solution/solve.sh','#!/bin/bash\nset -euo pipefail\ninstall -m 0644 /solution/{commission.py,equations.py,symengine.py} /work/\n',0o755)
   rng=random.Random(int(st['hash'][:15],16));seeds=[rng.randrange(1<<60) for _ in range(7)]
   write(test/'verify.py',(R/'scan_verify.tpl').read_text().replace('__SEEDS__',repr(seeds)));write(test/'test.sh',TEST,0o755)
   write(d/'environment/Dockerfile',(p/'environment/Dockerfile').read_text());write(d/'task.toml',TOML.replace('__CATEGORY__','data-processing'))
   cmd=['docker','run','--rm','--network','none','--name','scan-'+os.urandom(5).hex(),'--cpus','1.2','--memory','2g','--pids-limit','96','--read-only','--tmpfs','/tmp:rw,exec,size=160m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(pub)+':/work:rw','-v',str(test)+':/tests:ro','-v',str(cap)+':/capture:rw','lab-synth','bash','-c',"""set -eu
cc -O2 -std=c99 -shared -fPIC /work/readback.c -o /work/libreadback.so
python3 -B -c "import sys;sys.path.insert(0,'/tests');import verify;verify.main(capture=True);verify.main(extra=True)"
"""]
   try:q=subprocess.run(cmd,capture_output=True,timeout=104)
   except subprocess.TimeoutExpired:
    subprocess.run(['docker','rm','-f',cmd[cmd.index('--name')+1]],capture_output=True);raise
   if q.returncode:raise ValueError(q.stderr.decode(errors='replace')[-1250:])
   stats=json.loads((cap/'summary.json').read_text());assert stats['distinct']>=5 and stats['slowest']<20
   for f in ['commission.py','equations.py','symengine.py','libreadback.so']:(pub/f).unlink()
   for f in cap.glob('*.sqlite'):shutil.copyfile(f,pub/f.name)
   original=(p/'instruction.md').read_text().split('Implement **')[0];paras=original.split('\n\n')
   useful=[]
   for a in paras:
    if len(a.strip())<90 or len(a)>2200:continue
    if re.search(r'uniqu|planted|sufficien|confirm|guarante|monoton|worker receives|provided.*readings|given.*observations|observations.*match|observed count|/work/|job.json|\b(tests?|solution)\b',a,re.I):continue
    useful.append(a.strip())
   desc='\n\n'.join(useful[:3])
   ticket='# Commission the '+n.replace('-',' ')+' from the integrating scan log\n\n'
   if desc:ticket+=desc+'\n\n'
   ticket+='''The instrument response for one pulse is exactly the integer returned by the public function measurement in **/work/readback.c**. **/work/readback.py** exposes it as reading(settings, probe, config). The logger stores weighted counters rather than a separate reading for every pulse. Commission a bounded integer trim vector for the device and reconstruct the individual pulse values underlying the stored counters.

Implement **/work/commission.py**. The field client runs `python3 /work/commission.py INPUT.sqlite CALIBRATION.sqlite` with absolute filenames from a writable working directory as an ordinary user. Read the existing database and create the new calibration database at the second path; exit 0 within 90 seconds. Python 3.12, sqlite3 in the standard library, a C compiler and z3-solver==5.3.2.0 are installed. Standard output is not compared.

The input DDL and loader are in **/work/scan_book.py**. config_word is the known config vector in slot order; adjustment gives inclusive lower/upper bounds in settings-vector order. Slots within a vector are zero-based. pulse IDs are keys, not array indices. Each pulse's ordered pulse_word entries are its probe vector. A readout has an ordered tap sequence of (pulse ID, gain), a kind, integer bias, positive quantum and an observed integer. For a proposed settings vector the individual readings come from the native function. The exact counter law, including sign, order, hold decay, first edge and floor division, is the public **weighted_counter** in scan_book.py. Every readout must equal its observation. Any boxed integer settings reproducing them all are acceptable; no additional ordering, uniqueness or hidden preferred setting is required.

The output database must provide **trim(slot,value)** with exactly one integer row for each adjustment slot, and **predicted(pulse_id,value)** with exactly one integer row for every pulse ID, containing the individual native response under *those* settings. Row order is immaterial. **check(input_path, output_path, reading)** in scan_book.py implements these acceptance conditions.

Supported field scans are given by **build(path, seed, level, reading)** in **/work/scan_profile.py**, using the public profiles.py and native reading function, nonnegative 63-bit seeds and levels 1–4. The database has a feasible calibration; the seed and generating adjustments are not supplied as input. A small scan and matching commissioning result are **/work/example.sqlite** and **/work/example-calibration.sqlite**. You may use or import the public modules.
'''
   write(d/'instruction.md',ticket);os.rename(d,dest);h=dg(dest);info=read(R/'work'/(n+'.info'))
   write(R/'work'/(nm+'.info'),json.dumps(dict(slug=nm,core=n,fam='scan',idea=info['idea'])))
   write(R/'stats'/(nm+'.json'),json.dumps(dict(hash=h,core=n,fam='scan',**stats)));write(R/'probe'/(nm+'.json'),json.dumps(dict(hash=h,ok=True,n=3,kind='fresh independent native scan acquisitions and record replay')))
   print(time.strftime('%H:%M:%S'),'scan ready',nm,stats,flush=True)
 except Exception as e:write(w/'error',traceback.format_exc()[-1900:]);print('scan error',n,str(e).replace('\n',' ')[-165:],flush=True)
def main():
 seen=set();pend={}
 with ThreadPoolExecutor(7) as ex:
  while not (R/'SCAN_STOP').exists():
   pend={n:f for n,f in pend.items() if not f.done()}
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f)
    if len(pend)>=7:break
    if st.get('fam')!='synth' or n in seen or (R/'cand'/(n+'-commission')).exists():continue
    seen.add(n);pend[n]=ex.submit(run,n,st)
   time.sleep(3)
if __name__=='__main__':main()
PY
python3 -m py_compile scan_book.py scan_profile.py scan_solution.py scan_lane.py
python3 -u scan_lane.py > logs/scan 2>&1