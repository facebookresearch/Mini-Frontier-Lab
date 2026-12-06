"""Author-side differential/fuzz evidence. Runs in a disposable, read-only substrate container."""
import importlib.util,sys,os,random,json,sqlite3,collections,hashlib,time,signal,traceback
from pathlib import Path
sys.path[:0]=['/public','/testing','/testing/spec']
import profiles
F=os.environ['FAMILY']
if F not in ('rpc','compile'):import semantics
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
    if F=='jq':verify.one(seed,scale);return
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
