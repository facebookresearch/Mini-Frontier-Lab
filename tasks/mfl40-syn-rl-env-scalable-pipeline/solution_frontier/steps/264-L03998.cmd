cat > stress_author.py <<'PY'
from pathlib import Path
import time,json,sys,os,random,re,traceback
from concurrent.futures import ThreadPoolExecutor
from pack import R,write,sections
from sample import read
from modwrite import code
from api import chat
D=R/'stress';D.mkdir(exist_ok=True)
def author(p,what):
 n=p.stem;w=D/n;w.mkdir(exist_ok=True);s=sections(p.read_text());src=code(s.get('CONTRACT',''),'evaluate');orig=code(s.get('PROFILE',''),'make')
 if not src or not orig:return
 try:
  if what=='workload':
   prompt="""Build a production stress workload generator for the given exact, public, reference computation. Analyze its actual nested loops, rescans and temporal/structural cases. We need to measure a REAL superlinear slowdown while an appropriate general algorithm remains efficient. Write ONLY one Python 3.12 stdlib module defining make(seed, n, kind) -> JSON job. n is an integer size knob 16..65536, kind in 0..3, seed nonnegative 63-bit. All four kinds must respect the documented domain/actual reference preconditions; use a mix of overlapping/dense, correlated, sparse-adversarial and evolving real records as appropriate. Scale all relevant dimensions in proportion to n while keeping total serialized input O(n), at most ~25MB at 65536. Make the baseline do real costly work on all large jobs (typically quadratic). Avoid an oversized n² OUTPUT or baseline memory allocation, impossible validation, trivial constant pattern, repeated lookup of just a few distinct cases, precomputed answers, needless malformed edge cases, or real time dependence. Different seeds change meaningful data and answers; keep rich results affordable. The generator itself must be quick (O(n log n) or better), including on largest sizes. No imports from task modules. Work with the actual field names, limits promised by job format, and types. Choose real values: e.g. dense natural collision patterns with tie-breaking, churn, nontrivial range updates, multiple connected structures. Some small jobs must be suitable for direct exhaustive cross-checks."""
   user='Exact baseline:\n'+src+'\nOriginal small producer:\n'+orig+'\nTechnical overview:\n'+s.get('OVERVIEW','');want='make'
  else:
   prompt="""Implement a substantially faster but EXACTLY equivalent general algorithm to the given public baseline. Return only one complete Python 3.12 module defining solve(job) -> JSON value, no CLI. Work with the actual input format and genuine operating regimes. Preserve every type, multiplicity, ordering, boundary and deterministic tie. You may import semantics helpers if useful, but invoking the whole slow direct path or doing the same per-input rescans will not meet measured CPU deadlines. Use the real algorithmic structure (e.g. offline sweep, dynamic segment/fenwick indexes, reversible per-group state, monotone summaries, or graph decomposition where warranted). Dense runs with tens of thousands of records must be subquadratic and memory efficient. No third parties. Don't special-case fixture ids or generator seeds. Reason through tricky cases before coding."""
   user='Baseline:\n'+src+'\nOriginal suggested optimized version to improve or replace:\n'+s.get('PROGRAM','')[:15000]+'\nOriginal producer:\n'+orig[:10000]+'\nTechnical overview:\n'+s.get('OVERVIEW','');want='solve'
  content,*_=chat([dict(role='system',content=prompt),dict(role='user',content=user)],'d',10000 if what=='workload' else 14500,.47,what!='workload',budget=2500)
  v=code(content,want);assert v;write(w/(what+'.py'),v);print(time.strftime('%H:%M:%S'),n,what,flush=True)
 except Exception as e:print('scale author error',n,what,str(e)[:100],flush=True)
def main():
 seen=set();pend={};rng=random.Random(554)
 with ThreadPoolExecutor(55) as ex:
  while not (R/'STRESS_STOP').exists():
   pend={k:f for k,f in pend.items() if not f.done()};opts=[]
   for p in (R/'raw').glob('*.txt'):
    n=p.stem;info=read(R/'work'/(n+'.info'))
    if info.get('fam')!='fast':continue
    for typ in ('workload','optimized'):
     k=n,typ
     if k in seen or (D/n/(typ+'.py')).is_file():continue
     opts.append((rng.random() + .24*int((R/'cand'/n).exists()),k,p))
   opts.sort(reverse=True)
   for _,k,p in opts[:max(0,55-len(pend))]:seen.add(k);pend[k]=ex.submit(author,p,k[1])
   time.sleep(4)
if __name__=='__main__':main()
PY
python3 -m py_compile stress_author.py
python3 -u stress_author.py > logs/stress-author 2>&1