cat > learner_transfer.py <<'PY'
"""Across distinct problems, test immutable artifacts previously recovered from a missing-controller learner sandbox."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pack import R,write,dg
from sample import read
from blind import probe,entry
from select_rules import geth,duplicates
from author import deny
import os,subprocess,tempfile,json,hashlib,random,time,re
D=R/'learner-transfer';D.mkdir(exist_ok=True)
def run(j,p,target,code,ent):
 n,h=p.name,target['hash'];f=D/(j['task']+'--'+n+'.json')
 try:
  state,why=probe(p,code,ent)
  if dg(p)!=h:return
  write(f,json.dumps(dict(donor=j['task'],donor_hash=j['hash'],recipient=n,recipient_hash=h,learner_sha256=j['digest'],family=target['fam'],state=state,diagnostic=why[-370:])));print(time.strftime('%H:%M:%S'),target['fam'],j['task'],'=>',n,state,flush=True)
 except Exception as e:write(f.with_suffix('.error'),str(e)[-230:])
def main():
 opts=defaultdict(list);pairs=duplicates();core=lambda st:pairs.get(st.get('core'),st.get('core'))
 for z in (R/'stats').glob('*.json'):
  n=z.stem;st=read(z);p=R/'cand'/n;h=st.get('hash')
  if not h or not p.exists() or not geth('adm',n,h).get('ok') or deny.search(n):continue
  opts[st['fam']].append((p,st))
 donors=[read(z) for z in (R/'partial-replay').glob('*/*/*.json')];donors=[j for j in donors if j.get('state')=='passes_exact_original_verifier'];rng=random.Random(92843);rng.shuffle(donors);by=defaultdict(int);jobs=[]
 for j in donors:
  f=j['family'];n=j['task'];ent=entry(f,n)
  if not ent or by[f]>=8 or not j.get('matched_container'):continue
  with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
   ans=Path(tmp)/'entry';z=subprocess.run(['docker','cp',j['matched_container']+':'+ent,str(ans)],capture_output=True,timeout=13)
   if z.returncode or not ans.is_file() or hashlib.sha256(ans.read_text().encode()).hexdigest()!=j['digest']:continue
   code=ans.read_text()
  by[f]+=1;tokens=lambda nm:set(nm.split('-'))-{'field','sqlview','migration','release','repair'};a=tokens(n);st=read(R/'stats'/(n+'.json'));c=core(st);ls=[]
  for p,target in opts[f]:
   if p.name==n or c==core(target) or (D/(n+'--'+p.name+'.json')).exists():continue
   b=tokens(p.name);sim=len(a&b)/max(1,len(a|b));ls.append((sim+rng.random()*.06,p,target))
  ls.sort(reverse=True,key=lambda x:x[0]);subset=ls[:2];rng.shuffle(ls);subset+=ls[:4];seen=set()
  for _,p,target in subset:
   if p.name in seen:continue
   seen.add(p.name);jobs.append((j,p,target,code,entry(f,p.name)))
 rng.shuffle(jobs)
 with ThreadPoolExecutor(7) as ex:list(ex.map(lambda args:run(*args),jobs))
if __name__=='__main__':main()
PY
python3 -u learner_transfer.py > logs/learner-transfer 2>&1