python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/lab/pack.py');s=p.read_text().replace("  s['PROGRAM']=translate(s['CONTRACT'])", "  srcalt=R/'portable'/(slug+'.py')\n  s['PROGRAM']=translate(srcalt.read_text() if srcalt.exists() else s['CONTRACT'])")
s=s.replace(" seen={}\n with ThreadPoolExecutor", """ seen={};force=set(os.environ.get('PACK_RETRY_FAMS','').split(','))
 for p in (R/'raw').glob('*.txt'):
  e=R/'err'/(p.stem+'.txt')
  try:
   fam=json.loads((R/'work'/(p.stem+'.info')).read_text())['fam']
   if e.exists() and e.stat().st_mtime_ns>=p.stat().st_mtime_ns and fam not in force:seen[p.name]=p.stat().st_mtime_ns
  except Exception:pass
 with ThreadPoolExecutor""");p.write_text(s)
PY
mkdir -p /tmp/lab/portable
cat > /tmp/lab/portfix.py <<'PY'
import time,re,json,random,sys,os,ast,hashlib,traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from pack import sections,R,write
from modwrite import code
from api import chat
from sample import read
def fix(n,fam,issues):
 raw=R/'raw'/(n+'.txt');s=sections(raw.read_text());c=s.get('CONTRACT','');prof=s.get('PROFILE','')
 if not c or not prof:return
 try:
  if re.search(r'profiles.py", line|job = (?:json_form|wire)\(profiles.make|File "/tests/verify.py".*in one.*semantics.compute',issues,re.S) and ('unsupported' not in issues.lower()):
   target='profile'
  else:target='lower'
  if target=='profile':
   msg="Correct ONLY the input generator. It must return a properly structured, varied valid job for every seed. Preserve the original substantive workload. Real observed container failure:\n"+issues[-2000:]+'\nOriginal generator:\n'+prof+'\nExact public computation:\n'+c
   text,*_=chat([dict(role='system',content='Return a single complete Python module defining make(seed,scale). Python 3.12 stdlib only, no prose. Use only inputs admissible in this exact public program. Keep realistic hard interactions.'),dict(role='user',content=msg)],'d',8200,.32,False)
   v=code(text,'make');assert v;s['PROFILE']=v;nr='\n'.join('=== '+k+' ===\n'+s[k] for k in ('OVERVIEW','CONTRACT','PROFILE'));tmp=raw.with_suffix('.prof');tmp.write_text(nr);tmp.replace(raw)
  else:
   alt=R/'portable'/(n+'.py');key=hashlib.sha256(c.encode()).hexdigest()
   msg="""Rewrite this exact public Python computation into a smaller portable *implementation subset*, preserving its input/output semantics. Return only one complete Python module with compute(job). Do not change the file formats or weaken behavior. The result will be actually cross-checked against the original model. Avoid all method calls except .append/.extend on local arrays and dict.get/items/keys. Use one level of named functions, no nested def, defaults, recursion, lambdas, comprehensions if avoidable, imports, globals, exceptions, sets, nonlocal, sort keys, generator objects, advanced methods, keyword arguments, or implicit alias mutation. Use explicit helper functions, loops, integer arithmetic, simple if branches and index assignments. For sorting by composite key implement your own stable insertion sort over indices with direct explicit comparisons. Do not use tuples as dict keys. Explicitly update parent arrays after editing values. Avoid any change to semantics under ties or negative integer division. This is a compiler input, write the entire functional model.
Actual failure during lowering or differential test:
"""+issues[-2200:]+'\nPublic Python source:\n'+c+'\nProfile excerpt:\n'+prof[:6500]
   text,*_=chat([dict(role='user',content=msg)],'d',15800,.37,True,budget=2700)
   v=code(text,'compute');assert v;write(alt,v);raw.touch()
  print(time.strftime('%H:%M:%S'),n,target,flush=True)
 except Exception as e:print('portfix failed',n,repr(e)[:150],flush=True)
def main():
 pend={};seen={};cnt={};rng=random.Random(228)
 with ThreadPoolExecutor(44) as ex:
  while not (R/'PORTFIX_STOP').exists():
   pend={k:v for k,v in pend.items() if not v.done()};opts=[]
   for e in (R/'err').glob('*.txt'):
    n=e.stem
    if n in pend or cnt.get(n,0)>=2 or seen.get(n)==e.stat().st_mtime_ns or (R/'cand'/n).exists():continue
    fam=read(R/'work'/(n+'.info')).get('fam')
    if fam not in ('jq','ps') or not (R/'modules'/n/'ok').exists():continue
    opts.append((rng.random(),n,fam,e))
   opts.sort()
   for _,n,fam,e in opts[:max(0,44-len(pend))]:
    seen[n]=e.stat().st_mtime_ns;cnt[n]=cnt.get(n,0)+1;pend[n]=ex.submit(fix,n,fam,e.read_text())
   time.sleep(4)
if __name__=='__main__':main()
PY
pkill -TERM -f '^python3 -u pack.py' || true
cd /tmp/lab && PACK_RETRY_FAMS=ps,jq python3 -u pack.py 16 >> logs/pack 2>&1