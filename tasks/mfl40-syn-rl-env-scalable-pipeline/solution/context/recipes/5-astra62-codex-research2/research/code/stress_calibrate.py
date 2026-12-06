"""Calibrate actual CPU on the direct computation, cross-check optimized implementation and freeze direct outputs."""
import os,sys,signal,time,json,hashlib,random,math
from pathlib import Path
sys.path.insert(0,'/job');import semantics,workloads,optimized
O=Path('/out')
def dump(o):return json.dumps(o,ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
class Budget(Exception):pass
def timeout(*a):raise Budget
signal.signal(signal.SIGPROF,timeout)
def clocked(fun,b):
 signal.setitimer(signal.ITIMER_PROF,b)
 try:
  start=time.process_time();out=fun();return out,time.process_time()-start
 finally:signal.setitimer(signal.ITIMER_PROF,0)
def test(seed,n,k,limit=26,fastlimit=2.7):
 job,t=clocked(lambda:dump(workloads.make(seed,n,k)),2.0)
 if len(job)>22000000:raise ValueError('input too big')
 a=json.loads(job);b=json.loads(job)
 o,sec=clocked(lambda:optimized.solve(a),fastlimit)
 g,slow=clocked(lambda:semantics.evaluate(b),limit)
 so,sg=dump(o),dump(g)
 if so!=sg:raise ValueError(f'optimized != direct at n={n}, shape={k}: '+so[:125]+' vs '+sg[:125])
 if len(sg)>4000000:raise ValueError('output too large')
 return dict(seed=seed,n=n,kind=k,fast=round(sec,5),base=round(slow,5),input_bytes=len(job),output_bytes=len(sg),digest=sha(sg)),job,sg
def main():
 rng=random.Random(int(os.environ['CALIB_SEED']));trialseed=rng.randrange(1<<59);curve=[];maximum=None
 for n in [40,160,512,1408,3328,8192,17280,32768,65536]:
  try:a,_,_=test(trialseed,n,0)
  except Budget:
   if not curve:raise ValueError('even smallest workload exceeded exploration bound')
   left=curve[-1]['n'];right=n
   for _ in range(5):
    mid=(left+right)//2
    if mid<=left:break
    try:m,_,_=test(trialseed,mid,0)
    except Budget:right=mid;continue
    curve.append(m)
    if 6.4<=m['base']<=23:maximum=mid;break
    left=mid
   break
  curve.append(a);(O/'curve.json').write_text(dump(curve))
  if a['base']>=6.4:
   maximum=n;break
  if n>=8192 and a['base']<0.018 and a['input_bytes']<50000:break
 if not maximum:raise ValueError('no directly demonstrated CPU gap before size cap; curve '+str([(x['n'],x['base'],x['fast']) for x in curve]))
 cand=curve[-1]
 if cand['fast']>=1.9 or cand['base']<7*max(.005,cand['fast']):raise ValueError('insufficient reference headroom')
 specs=[];extra=[];distinct=set();slow=0
 for i,(n,k) in enumerate([(29,0),(40,1),(51,2),(62,3),(90,1),(min(160,maximum),2),(maximum,0),(maximum*3//4,1),(maximum,2),(maximum*4//5,3),(maximum,0),(maximum,1),(51,3),(maximum//2,1),(maximum,0)]):
  seed=rng.randrange(1<<62)
  rec,job,result=test(seed,n,k,46,2.7)
  if rec['fast']>=2.2:raise ValueError('optimized peak lacks margin')
  if i==0:(O/'example.json').write_text(job+'\n');(O/'example-result.json').write_text(result+'\n')
  if i<12:specs.append(rec);distinct.add(rec['digest']);slow+=int(rec['base']>5.6)
  else:extra.append(rec)
 if slow<2 or len(distinct)<5:raise ValueError('need ≥2 full instances actually too slow for direct worker, ≥5 different outputs')
 (O/'cert.json').write_text(dump(dict(maximum=maximum,curve=curve,main=specs,fresh=extra,slow=slow,distinct=len(distinct))))
if __name__=='__main__':main()
