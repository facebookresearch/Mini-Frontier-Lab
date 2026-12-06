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
  assert isinstance(c,list) and 0<len(lo)<=96 and 0<len(qs)<=256 and all(isinstance(v,list) and len(v)<=1024 and all(type(i) is int and abs(i)<=2**40 for i in v) for v in [lo,hi,x,c,*qs])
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
