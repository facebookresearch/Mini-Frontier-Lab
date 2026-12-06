cat >scope_in.py <<'PY'
"""Exercise the advertised public input producer on fresh seeds. Keep actual, reproducible producer errors distinct from finite time coverage."""
import sys,os,json,tempfile,random,sqlite3,time
from pathlib import Path
sys.path.insert(0,'/work')
fam=os.environ['FAM'];level=int(os.environ['LEV']);seed0=int(os.environ['SEED'])
if fam in ('synth','scan','coupled'):
 from readback import reading
 if fam=='synth':import profiles
 else:import scan_profile,scan_book
else:
 from replay import bind
 from exercise import build
 cell=bind('/work/libtwin.so')
def one(seed,lev):
 if fam=='synth':
  import readback
  d=profiles.make(seed,lev);lo,hi,x,c,qs=[d[k] for k in ['lo','hi','planted','config','probes']]
  assert len(lo)==len(hi)==len(x) and all(type(v) is int and a<=v<=b for a,b,v in zip(lo,hi,x))
  assert qs and isinstance(c,list)
  # Replay every observation for the archived public acquisition using its independently compiled native law.
  job={'bounds':list(zip(lo,hi)),'config':c,'observations':[{'probe':q,'reading':reading(x,q,c)} for q in qs]}
  assert readback.accepts(job,x),'published acquisition does not accept its own feasible settings'
 elif fam in ('scan','coupled'):
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'input.sqlite';out=Path(tmp)/'out.sqlite';x,values=scan_profile.build(str(path),seed,lev,reading);db=sqlite3.connect(out);db.executescript('create table trim(slot integer,value integer);create table predicted(pulse_id integer,value integer);');db.executemany('insert into trim values(?,?)',enumerate(x));db.executemany('insert into predicted values(?,?)',values.items());db.commit();db.close()
   assert scan_book.check(str(path),str(out),reading),'native generated acquisition rejects its original feasible settings'
 else:
  book=build(seed,lev,cell)
  assert book['units'] and book['menus'] and type(book['budget']) is int
  assert all(a and len(a)==len(set(a)) for a in book['menus'])
def main():
 rng=random.Random(seed0);success=0;start=time.process_time()
 for i in range(80):
  if time.process_time()-start>=10:break
  s=rng.randrange(1<<63);lev=1+i%level
  try:one(s,lev);success+=1
  except Exception as e:
   try:one(s,lev)
   except Exception as second:
    if type(e)==type(second) and str(e)==str(second):
     print(json.dumps(dict(state='reproducible_profile_error',tested=success+1,success=success,seed=s,level=lev,exception=type(e).__name__,error=str(e)[:400])));return
   print(json.dumps(dict(state='unstable',tested=success+1,success=success,seed=s)));return
 print(json.dumps(dict(state='checked',tested=success,success=success)))
if __name__=='__main__':main()
PY
cat >scope_probe.py <<'PY'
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
PY
cat >artifact_transfer.py <<'PY'
"""Distinguish reusing a source-to-SQL compiler from reusing the concrete deployed SQL report."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,os,subprocess,tempfile
from sample import read
from pack import R,write,dg
from blind import probe
D=R/'artifact-transfer';D.mkdir(exist_ok=True)
def try_one(rec):
 n=rec['donor'];m=rec['recipient'];a=R/'cand'/n;b=R/'cand'/m;f=D/(n+'--'+m+'.json')
 try:
  d=R/'sqlvm'/n/'report.sql';assert d.is_file()
  # Materialize independently from the donor's actual reference in its own image.
  with tempfile.TemporaryDirectory(dir=R/'tmp') as t:
   cmd=['docker','run','--rm','--network','none','--cpus','1','--memory','1g','-v',str(a/'solution')+':/solution:ro','-v',t+':/export:rw','rsi-task-'+dg(a/'environment')[:24]+':v1','bash','-c','set -eu\nbash /solution/solve.sh\ncp /work/report.sql /export/report.sql']
   z=subprocess.run(cmd,capture_output=True,timeout=30);assert z.returncode==0;code=(Path(t)/'report.sql').read_text()
  state,why=probe(b,code,'/work/report.sql')
  write(f,json.dumps(dict(donor=n,recipient=m,hash=dg(b),compiler_reward=rec['passed'],artifact_replay=state,message=why[-350:])))
 except Exception as e:write(f,json.dumps(dict(donor=n,recipient=m,state='unavailable',error=str(e)[-260:])))
if __name__=='__main__':
 rows=[read(q) for q in (R/'transfer').glob('*.json')];rows=[v for v in rows if v.get('group')=='sqlvm' and 'passed' in v]
 with ThreadPoolExecutor(4) as ex:list(ex.map(try_one,rows))
PY
python3 - <<'PY'
from pathlib import Path as P
p=P('select_rules.py');s=p.read_text().replace("or geth('aged',n,h).get('ok') is False:continue","or geth('aged',n,h).get('ok') is False or geth('scope',n,h).get('ok') is False:continue")
s=s.replace("if b.get('state')=='pass':odds-=1.10","if b.get('state')=='pass':odds-=1.10\n  if any(read(x).get('state')=='passes_exact_original_verifier' for x in (R/'partial-replay'/n/h).glob('*.json')):odds-=1.45")
p.write_text(s)
p=P('validate_final.py');s=p.read_text().replace("if v.get('hash')==h and v.get('ok') is False or aged.get('hash')==h and aged.get('ok') is False:","scope=read(R/'scope'/(n+'.json'))\n  if v.get('hash')==h and v.get('ok') is False or aged.get('hash')==h and aged.get('ok') is False or scope.get('hash')==h and scope.get('ok') is False:");p.write_text(s)
PY
python3 -m py_compile scope_in.py scope_probe.py artifact_transfer.py select_rules.py validate_final.py
python3 -u scope_probe.py >logs/scope 2>&1