cat >transfer_study.py <<'PY'
"""Run unmodified reference payloads on other domain cores; do not mistake a reusable implementation for 100 unique mechanisms."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import json,os,time,random,subprocess,hashlib
from pack import R,write,dg
from sample import read
from select_rules import geth
D=R/'transfer';D.mkdir(exist_ok=True)
def run(a,b,st,group):
 n=a.name;m=b.name;cid='xfer-'+os.urandom(5).hex();img='rsi-task-'+dg(b/'environment')[:24]+':v1';k=D/(n+'--'+m+'.json')
 try:
  cmd=['docker','run','--rm','--name',cid,'--network','none','--cpus','1','--memory','1800m','--pids-limit','96','-v',str(a/'solution')+':/solution:ro','-v',str(b/'tests')+':/tests:ro','-e','PYTHONDONTWRITEBYTECODE=1',img,'bash','-c','set -eu\nmkdir -p /logs/verifier\nbash /solution/solve.sh > /tmp/install.out 2>&1\nbash /tests/test.sh > /tmp/grade.out 2>&1 || true\ncat /logs/verifier/reward.txt']
  r=subprocess.run(cmd,capture_output=True,timeout=140)
  assert r.returncode==0 and r.stdout.strip() in (b'0',b'1'),(r.returncode,r.stderr[-220:])
  out=dict(donor=n,recipient=m,recipient_hash=st['hash'],donor_solution=dg(a/'solution'),group=group,passed=int(r.stdout.strip()),placed_without_edits=True)
  write(k,json.dumps(out));print(time.strftime('%H:%M:%S'),group,n,'=>',m,out['passed'],flush=True)
 except subprocess.TimeoutExpired:subprocess.run(['docker','rm','-f',cid],capture_output=True);write(k,json.dumps(dict(group=group,other='timeout')))
 except Exception as e:write(k,json.dumps(dict(group=group,other=str(e)[:280])))
def main():
 rng=random.Random(11623);groups=defaultdict(list);seen=set()
 for f in sorted((R/'stats').glob('*.json')):
  s=read(f);fam=s.get('fam');n=f.stem;p=R/'cand'/n
  if not p.is_dir() or not geth('adm',n,s.get('hash')).get('ok'):continue
  if fam in ('scan','synth','coupled') and s.get('c_source_solver'):g=fam+'/source-derived'
  elif fam in ('scan','synth'):g=fam+'/prior'
  elif fam in ('archive','sqlvm','ps','campaign-long'):g=fam
  else:continue
  c=(g,s.get('core',n))
  if c in seen:continue
  seen.add(c);groups[g].append((p,s))
 with ThreadPoolExecutor(6) as ex:
  fs=[]
  for g,arr in groups.items():
   rng.shuffle(arr)
   for (a,u),(b,v) in zip(arr[:6],arr[6:12]):
    if not (D/(a.name+'--'+b.name+'.json')).is_file():fs.append(ex.submit(run,a,b,v,g))
  for f in fs:f.result()
if __name__=='__main__':main()
PY
cat >diversify.py <<'PY'
"""Prefer a varied commissioning workload when substantially the same inverse pipeline transfers intact across devices."""
import math,re,hashlib
from collections import Counter
def signature(p,fam):
 f=p/'environment/work/readback.c'
 if not f.is_file():return 'other'
 c=f.read_text().split('word measurement(',1)[-1]
 # Describe substantive computational structure independent of parameter and setting names.
 bits=[]
 for name,pat in [('recurrence',r'for\s*\('),('piecewise',r'\?|\bif\s*\('),('product',r'\btimes\('),('wrapped',r'\bfrem\('),('shift',r'\b(?:lshiftw|rshiftw)\('),('quantized',r'\bfdivi\('),('lookup',r'slot\([^\n;]{0,42}slot\('),('clipped',r'\b(?:larger|smaller|magnitude)\(')]:
  c2=len(re.findall(pat,c));bits.append(2 if c2>4 else int(c2>0))
 return tuple(bits)
def choose(rows,limit):
 left=list(rows);selected=[];count=0;by=Counter();avail=[];others=[]
 for r in left:
  if r[5] in ('scan','synth','coupled'):
   tag=signature(r[3],r[5]);avail.append((r,tag))
  else:others.append(r)
 i=0
 while len(selected)<limit and (i<len(others) or avail):
  def value(q):
   r,t=q;return r[0]-(.0075*max(0,count-13)+.032*by[t])
  ix=max(range(len(avail)),key=lambda z:value(avail[z])) if avail else None
  if i<len(others) and (ix is None or others[i][0]>=value(avail[ix])):
   selected.append(others[i]);i+=1
  else:
   r,t=avail.pop(ix);count+=1;by[t]+=1;selected.append(r)
 return selected
PY
python3 - <<'PY'
from pathlib import Path as P
p=P('select_rules.py');s=p.read_text().replace("'fieldbook':.77,","'fieldbook':.77,'coupled':.70,").replace("if f=='scan' or f=='synth':","if f in ('scan','synth','coupled'):").replace("if fam=='campaign-long' and","if fam=='coupled' and st.get('peeled')==0:odds+=.42\n  if fam=='campaign-long' and");p.write_text(s)
p=P('curate.py');s=p.read_text().replace("cores.add(core);filtered.append(r[:4])","cores.add(core);filtered.append(r)").replace("rows=filtered[:400];","from diversify import choose as balance\n rows=[r[:4] for r in balance(filtered,400)];");p.write_text(s)
PY
python3 -m py_compile transfer_study.py diversify.py curate.py
python3 -u transfer_study.py >logs/transfer 2>&1