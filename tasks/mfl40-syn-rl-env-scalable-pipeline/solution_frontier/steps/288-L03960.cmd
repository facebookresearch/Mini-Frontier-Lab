python3 - <<'PY'
from pathlib import Path
p=Path('exercise_more.py');s=p.read_text().replace("sys.path.insert(0,'/tests');import verify","sys.path.insert(0,'/tests');import verify\nverify.example=None;verify.baseline_max=0")
p.write_text(s)
PY
cat > learner_triage.py <<'PY'
"""Re-run any secondary measurement with a broken test setup; bring real oracle/profile discrepancies into the same gate."""
from pathlib import Path
import time,json,traceback,random
from concurrent.futures import ThreadPoolExecutor
from pack import R,write,dg
from sample import read
from learner_diff import exercise,modify,entry
def triage(f):
 n=f.parents[2].name;h=f.parents[1].name;k=int(f.parent.name);st=read(R/'stats'/(n+'.json'));fam=st.get('fam');w=f.parent;j=read(f)
 # Safe reference to the *snapshotted* old files used in the authentic attempt, even after growth.
 p=None
 for key in (R/'studies').glob('*/key.json'):
  info=read(key).get(n)
  if info and info['hash']==h and k in info.get('seeds',range(1,info['k']+1)):
   p=key.parent/'tasks'/n;break
 if not p:return
 if any("name 'baseline_max'" in z[2] for z in j.get('mismatch',[])):
  write(w/'first-invalid-comparison.json',json.dumps(j));a=read(w/'generalize.json');write(w/'first-invalid-exercise.json',json.dumps(a))
  rng=random.Random(int(h[:12],16)^k^5642)
  rows=[[rng.randrange(1<<62),1+i%2] for i in range(24)]
  new=exercise(p,fam,entry(fam,n),(w/'implementation').read_text(),rows);write(w/'generalize.json',json.dumps(new))
  if not new.get('mismatch'):f.unlink(missing_ok=True);return
  ref=(p/'solution/solve.sh').read_text().split("<<'REFERENCE_END'\n",1)[1].split('\nREFERENCE_END\n',1)[0]
  j=exercise(p,fam,entry(fam,n),ref,[z[:2] for z in new['mismatch']]);write(f,json.dumps(j))
 if j.get('mismatch'):
  bad=j['mismatch']
  if any("name 'baseline_max'" in z[2] for z in bad):return
  v=read(R/'probe'/(n+'.json'));stamp=w/'shared-problem.json';write(stamp,json.dumps(bad))
  if st.get('hash')!=h or v.get('hash')==h and v.get('ok')==False:return
  # Independent challenge produced a concrete supported seed on which the real oracle also fails.
  write(R/'probe'/(n+'.json'),json.dumps(dict(hash=h,ok=False,issues=[f'Actual additional independent seed {z[0]}, level {z[1]}, oracle error on public profile: {z[2]}' for z in bad],origin='agent-vs-reference differential',prior_probe=v)))
  print(time.strftime('%H:%M:%S'),'withheld shared determinable defect',n,bad[:1],flush=True)
 else:modify(n,h)
def main():
 seen=set();pend={}
 with ThreadPoolExecutor(5) as ex:
  while not (R/'LEARNER_STOP').exists():
   pend={k:x for k,x in pend.items() if not x.done()}
   for f in (R/'learner').glob('*/*/*/comparison.json'):
    if f in seen or len(pend)>=5:continue
    seen.add(f);pend[f]=ex.submit(triage,f)
   time.sleep(4)
if __name__=='__main__':main()
PY
python3 -m py_compile learner_triage.py
python3 -u learner_triage.py > logs/learner-triage 2>&1