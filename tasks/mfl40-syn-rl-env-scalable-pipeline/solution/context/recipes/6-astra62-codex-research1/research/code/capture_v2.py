"""Author-side isolated capture and independent differential validation."""
import copy, importlib.util, json, os, sys,time,traceback,random,signal
from pathlib import Path
sys.path.insert(0,'/src')
from checklib import *
import model, fixtures
method=os.environ['METHOD']
seed=714392
small_seeds=[seed,19523,4171901]
returned={}; example=None; counts=[]; diff=0; slow=[]; fastmax=0.
def norm(x):return json.loads(dump(x))
def put(x,y):
    global example
    if example is None: example={'input':x,'answer':y}
if method=='sql':
    schema=Path('/src/schema.sql').read_text(); sql=Path('/src/answer.sql').read_text()
else:
    import answer
def alarm(signum,frame): raise TimeoutError('CPU budget reached during capture')
signal.signal(signal.SIGPROF,alarm)
def timed(func,t,*args):
    start=time.process_time()
    signal.setitimer(signal.ITIMER_PROF,t)
    try:return func(*args),time.process_time()-start
    finally:signal.setitimer(signal.ITIMER_PROF,0.)
for si,s in enumerate(small_seeds):
    arr=[]
    for j,data in enumerate(fixtures.cases(s)):
        if j>260:raise ValueError('too many cases')
        try:
            if method=='sql':
                db=normdb(schema,data); gold=bag(model.report(copy.deepcopy(db))); got=sqlout(schema,sql,data,model.COLUMNS)
                if any(type(v) not in (str,int,type(None)) for row in gold for v in row):raise ValueError('bad column types')
                if dump(got)!=dump(gold): raise ValueError('SQL: expected '+str(gold)[:550]+' got '+str(got)[:550])
                put(data,gold);arr.append(dump(gold))
            elif method=='inverse':
                ctx,src=norm(data)
                if not model.valid(ctx,src):raise ValueError('constructed source not valid')
                obs=norm(model.encode(ctx,src))
                ans,elapsed=timed(answer.solve,8,copy.deepcopy(ctx),copy.deepcopy(obs))
                ans=norm(ans)
                if not roundtrip(model,ctx,obs,ans):raise ValueError('reference source does not pass valid+encode')
                put({'context':ctx,'observation':obs},src);arr.append(dump(obs))
                fastmax=max(fastmax,elapsed)
            elif method=='perf':
                d=norm(data)
                gold,el=timed(model.evaluate,3,copy.deepcopy(d))
                got,elapsed=timed(answer.solve,4,copy.deepcopy(d))
                if dump(got)!=dump(gold): raise ValueError('diff on '+str(d)[:300]+' expected '+str(gold)[:350]+' got '+str(got)[:350])
                put(d,gold);arr.append(dump(gold));fastmax=max(fastmax,elapsed)
            else: raise ValueError(method)
        except Exception as e:raise RuntimeError(f'{method} seed={s} index={j}: {e}') from e
    if len(arr)<6 or len(set(arr))<3: raise ValueError('too few distinct fixtures/behaviors: '+str((len(arr),len(set(arr)))))
    counts.append(len(arr));diff+=len(arr)
if method=='perf':
    import hashlib
    large=[]
    for j,d in enumerate(fixtures.cases(seed,large=True)):
        d=norm(d)
        if len(dump(d))>8500000:raise ValueError('scale case too large')
        ans,elapsed=timed(answer.solve,4.75,copy.deepcopy(d))
        fastmax=max(fastmax,elapsed)
        large.append(hashlib.sha256(dump(ans).encode()).hexdigest())
        try:
            other,e=timed(model.evaluate,1.6,copy.deepcopy(d))
            if dump(other)!=dump(ans):raise ValueError('full-scale differential mismatch')
            slow.append(e)
        except TimeoutError:slow.append(None)
        if j>=3:raise ValueError('too many scale cases')
    if len(large)<1:raise ValueError('no large workload')
    returned['gold']=large
print(json.dumps(dict(**returned,example=example,counts=counts,small_agreement=diff,baseline=slow,max_cpu=fastmax),allow_nan=False))
