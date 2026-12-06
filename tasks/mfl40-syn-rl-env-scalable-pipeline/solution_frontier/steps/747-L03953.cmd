cat > prior_release.py <<'PY'
"""Check working-guide prose on every fieldbook and old-command regressions independently of parity of a common new build."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from pack import R,write,dg
from select_rules import geth
from sample import read
from repo_pack import run
from repo_guardfix import main as guardfix
from release_review import demo
import json,os,time,random
D=R/'old-compat';D.mkdir(exist_ok=True)
def job(n,st):
 h=st['hash'];p=R/'cand'/n;w=D/n;w.mkdir(exist_ok=True)
 try:
  if not geth('demorun',n,h):demo(n,p,st)
  if st['fam']!='repo':return
  pub=p/'environment/work';slug=next(x.name for x in (pub/'archive').iterdir() if x.name!='released.c.gz');parent=R/'cand'/st['base'];old=parent/'environment/work/archive'/slug;assert old.exists();bind=[(pub,'/work','ro'),(p/'tests','/tests','ro'),(old,'/old','ro')];cmd='''import json,sys,random,shutil;sys.path.insert(0,'/tests');import verify,old_release_cases
random.seed(938471);fs=list(old_release_cases.cases());verify.stage(True);new=[verify.run(f,True) for f in fs];q=verify.ROOT/verify.CMD[1:];shutil.copyfile('/old',q);q.chmod(0o755);old=[verify.run(f,True) for f in fs];print(json.dumps({'compared':len(fs),'differences':[(i,str(fs[i].get('name',''))) for i in range(len(fs)) if old[i]!=new[i]]}))'''
  j=json.loads(run('lab-portable',bind,['python3','-B','-c',cmd],200,True));assert j['compared']>0
  if dg(p)!=h:return
  j.update(hash=h,ok=not j['differences'],task=n);write(w/(h+'.json'),json.dumps(j));print(time.strftime('%H:%M:%S'),n,j['compared'],len(j['differences']),flush=True)
  if j['differences']:
   try:guardfix(n,st)
   except Exception as e:write(w/(h+'.repair-error'),str(e)[:360])
 except Exception as e:write(w/(h+'.error'),str(e)[:300])
def main():
 seen=set();pd={};rng=random.Random(819)
 with ThreadPoolExecutor(6) as ex:
  while not (R/'PRIOR_STOP').exists():
   pd={k:q for k,q in pd.items() if not q.done()};a=[]
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f);h=st.get('hash');fam=st.get('fam');v=geth('demorun',n,h) if fam=='fieldbook' else {}
    if fam not in ('repo','fieldbook') or not h or n in pd or (n,h) in seen or (D/n/(h+'.json')).is_file() or fam=='fieldbook' and v:continue
    a.append((2*(fam=='repo')+2*(Path('/app/output/tasks')/n).is_dir()+rng.random(),n,st))
   for _,n,st in sorted(a,reverse=True)[:max(0,6-len(pd))]:seen.add((n,st['hash']));pd[n]=ex.submit(job,n,st)
   time.sleep(4)
if __name__=='__main__':main()
PY
python3 -u prior_release.py > logs/prior-release 2>&1