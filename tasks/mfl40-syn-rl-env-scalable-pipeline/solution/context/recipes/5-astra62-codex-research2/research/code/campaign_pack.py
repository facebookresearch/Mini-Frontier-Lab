from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,random,json,os,tempfile,re,shutil,sys,subprocess,traceback,hashlib
from pack import R,write,dg,sections,TOML,TEST
from sample import read
from modwrite import code
from synthc import translate
from numeric_normalize import normalize
D=R/'campaign';D.mkdir(exist_ok=True)
def make(f):
 n=f.stem;w=D/n;w.mkdir(exist_ok=True);dest=R/'cand'/n
 if dest.exists():return
 try:
  sc=sections(f.read_text());m=code(sc['CONTRACT'],'measure');l=code(sc['PROFILE'],'layout');s=sc['OVERVIEW'];assert m and l and len(s)>120
  m=normalize(m);c=translate(m)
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
