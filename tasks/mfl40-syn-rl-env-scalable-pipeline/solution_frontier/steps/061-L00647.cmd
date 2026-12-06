cat > /tmp/lab/fuzz-in.py <<'PY'
"""Author-side differential/fuzz evidence. Runs in a disposable, read-only substrate container."""
import importlib.util,sys,os,random,json,sqlite3,collections,hashlib,time,signal,traceback
from pathlib import Path
sys.path[:0]=['/public','/testing']
import profiles,semantics
F=os.environ['FAMILY']
import verify
def loadprog():
 spec=importlib.util.spec_from_file_location('ref','/tmp-ref/answer.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def canon(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))
def wire(x):return json.loads(canon(x))
class Budget(Exception):pass
def alarm(a,b):raise Budget('per-call CPU audit limit')
signal.signal(signal.SIGPROF,alarm)
def timed(s,fn):
 signal.setitimer(signal.ITIMER_PROF,s)
 try:return fn()
 finally:signal.setitimer(signal.ITIMER_PROF,0)
def main():
 rng=random.Random(int(os.environ['FUZZ_SEED']))
 n=25 if F in ('sql','inv','codec','fast') else 14
 seed=scale=0;done=0
 rec=dict(ok=True,n=0,issues=[],baseline=[],cpu_max=0)
 if F in ('inv','opt','fast','codec','rpc','compile'):prog=loadprog()
 try:
  for i in range(n):
   seed=rng.randrange(1<<63);scale=(i%4+1) if F!='fast' else (1+i%2)
   t=time.process_time()
   def check():
    if F=='xslt':verify.one_xslt(seed,scale);return
    if F=='ps':verify.one_ps(seed,scale);return
    v=wire(profiles.make(seed,scale))
    if F=='sql':
     db=verify.db_input(v);expected=list(semantics.report(db));ans=list(db.execute(Path('/tmp-ref/report.sql').read_text()))
     if verify.bag(ans)!=verify.bag(expected):raise ValueError(f'SQL/Python mismatch: got {str(ans)[:250]} expected {str(expected)[:250]}')
     db.close()
    elif F in ('opt','inv'):
     got=wire(prog.solve(wire(v)))
     if not semantics.accept(v,got):raise ValueError('reference witness rejected by public predicate')
    elif F=='codec':
     if not semantics.valid(v):raise ValueError('public profile gives invalid object')
     blob=bytes(semantics.encode(v));ans=wire(prog.decode(blob))
     if not semantics.valid(ans) or bytes(semantics.encode(ans))!=blob:raise ValueError('reference decoder does not roundtrip')
    elif F=='fast':
     got=wire(prog.solve(wire(v)));expected=wire(semantics.evaluate(v))
     if canon(got)!=canon(expected):raise ValueError(f'solver {str(got)[:200]} != direct {str(expected)[:200]}')
    elif F in ('rpc','compile'):
     verify.one(seed,scale)
   timed(6 if F!='opt' else 20,check)
   done+=1;rec['n']=done;rec['cpu_max']=max(rec['cpu_max'],time.process_time()-t)
 except Budget:
  rec['partial']=f'resource-intensive extra case seed={seed}, scale={scale}'
 except Exception as e:
  rec.update(ok=False,issues=[f'seed={seed}, scale={scale}: {type(e).__name__}: {e}'],trace=traceback.format_exc()[-1350:])
 if rec['ok'] and F=='fast':
  for seed,scale in zip(verify.SEEDS,verify.STAGES):
   if scale!=4:continue
   try:
    v=wire(profiles.make(seed,scale));t=time.process_time()
    expected=wire(timed(13.0,lambda:semantics.evaluate(v)));dt=time.process_time()-t
    rec['baseline'].append(round(dt,5))
    got=prog.solve(wire(v))
    if canon(got)!=canon(expected):
     rec.update(ok=False,issues=[f'full-size seed={seed}, scale=4: optimized and direct results disagree']);break
   except Budget:rec['baseline'].append('over13');break
   except Exception as e:rec.update(ok=False,issues=[f'full-size seed={seed}, scale=4: {e}']);break
  if rec['baseline'] and all(isinstance(t,float) and t<10 for t in rec['baseline']):rec['wrapper_likely']=True
 print(json.dumps(rec))
if __name__=='__main__':main()
PY
cat > /tmp/lab/probe.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,json,subprocess,time,sys,tempfile,random,shutil
from pack import R
from sample import read
def one(p,st):
 nm=p.name;h=st['hash'];fam=st['fam']
 if fam not in ('xslt','ps','opt','inv','codec','fast','sql','rpc','compile'):return
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='probe-') as t:
   td=Path(t);prog=(p/'solution/solve.sh').read_text().split("<<'REFERENCE_END'\n",1)[1].split('\nREFERENCE_END\n',1)[0]
   answer={'sql':'report.sql','ps':'filter.ps','xslt':'transform.xsl'}.get(fam,'answer.py');(td/answer).write_text(prog)
   image={'xslt':'lab-xslt','ps':'lab-ps','opt':'lab-math'}.get(fam,'python:3.12-slim-bookworm')
   work=p/'environment/work';cmd=['docker','run','--rm','--name','lp-'+nm[:60]+'-'+os.urandom(3).hex(),'--read-only','--network','none','--pids-limit','100','--cpus','1.2','--memory','2g','--tmpfs','/tmp:rw,exec,mode=1777,size=250m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=17','-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','-e','FAMILY='+fam,'-e','FUZZ_SEED='+str(int(h[:12],16)),'-v',f'{work}:/public:ro','-v',f'{td}:/tmp-ref:ro','-v',f'{p}/tests:/testing:ro','-v',f'{R}/fuzz-in.py:/fuzz.py:ro']
   if fam in ('ps','xslt','rpc','compile'):
    pub=td/'work';shutil.copytree(work,pub);shutil.copyfile(td/answer,pub/({'rpc':'client.py','compile':'compile.py'}.get(fam,answer)));pub.chmod(0o755)
    cmd+=['-v',f'{pub}:/work:ro']
   proc=subprocess.run(cmd+[image,'python3','-B','/fuzz.py'],capture_output=True,timeout=140)
   try:rec=json.loads(proc.stdout.decode().strip().splitlines()[-1]);assert isinstance(rec,dict) and 'ok' in rec
   except Exception:raise ValueError(proc.stderr.decode(errors='replace')[-1200:])
  rec.update(hash=h);t=R/'probe'/(nm+'.tmp');t.write_text(json.dumps(rec));t.replace(t.with_suffix('.json'))
  print(time.strftime('%H:%M:%S'),nm,rec['ok'],str(rec['issues'])[:240],rec.get('baseline'),flush=True)
 except Exception as e:print('probe issue',nm,str(e)[:330],flush=True)
def main():
 seen=set();pending={};rng=random.Random(841)
 with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 10) as ex:
  while not (R/'PROBE_STOP').exists():
   pending={k:v for k,v in pending.items() if not v.done()}
   opts=[]
   for f in (R/'stats').glob('*.json'):
    st=read(f);nm=f.stem;h=st.get('hash')
    if not h or (nm,h) in seen or read(R/'probe'/f.name).get('hash')==h:continue
    opts.append((rng.random()+(0.1 if st['fam'] in ('sql','inv','opt') else 0),nm,st))
   opts.sort(reverse=True)
   for _,nm,st in opts[:max(0,ex._max_workers-len(pending))]:
    seen.add((nm,st['hash']));pending[nm]=ex.submit(one,R/'cand'/nm,st)
   time.sleep(2.0)
if __name__=='__main__':main()
PY
cat > /tmp/lab/sample-control.json <<'EOF'
{"cap":150,"batch":10,"k":2,"fams":["sql","inv","codec","fast","opt","xslt","ps","rpc","compile"],"priority":{"xslt":2,"ps":2,"opt":2,"sql":1.1,"fast":1.2,"inv":1.3,"codec":0}}
EOF
cd /tmp/lab && python3 -u probe.py 10 > logs/probe 2>&1