"""Stress reference queries and actual independently replayable learner queries on public, legal document batches."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pack import R,write,dg
from sample import read
from select_rules import geth
from blind import entry,probe
from learner_diff import artifact
import json,os,subprocess,re,time,random,hashlib,tempfile,sys,shutil
D=R/'sql-batches';D.mkdir(exist_ok=True)
def get_code(j,p):
 if j.get('matched_container'):
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   f=Path(td)/'q';z=subprocess.run(['docker','cp',j['matched_container']+':/work/report.sql',str(f)],capture_output=True,timeout=14);assert z.returncode==0 and f.is_file();a=f.read_text();assert hashlib.sha256(a.encode()).hexdigest()==j['digest'];return a
 answers=artifact(read(Path(j['trajectory'])), '/work/report.sql')
 for a in answers[:2]:
  if probe(p,a,'/work/report.sql')[0]=='pass':return a
 raise ValueError('no independently passing learner query')
def investigate(p,h,label,j=None):
 n=p.name;w=D/n/h;w.mkdir(parents=True,exist_ok=True);f=w/(label+'.json');img='rsi-task-'+dg(p/'environment')[:24]+':v1';lev=int(re.search(r'(?m)^MAX_LEVEL\s*=\s*(\d+)',(p/'tests/verify.py').read_text())[1]);cid='sqlbatch-'+os.urandom(5).hex()
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   opts=['docker','run','--rm','--name',cid,'--network','none','--cpus','1','--memory','1g','--pids-limit','60','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-e','MAX_LEVEL='+str(lev),'-e','PANEL_SEED='+str(int(h[:14],16)^651327),'-v',str(R/'sql_batch_in.py')+':/study.py:ro']
   if j:
    src=get_code(j,p);q=Path(td)/'query';write(q,src);opts+=['-v',str(q)+':/work/report.sql:ro',img,'python3','-B','/study.py'];(w/(label+'.sql')).write_text(src)
   else:opts+=['-v',str(p/'solution')+':/solution:ro',img,'bash','-c','set -eu\nbash /solution/solve.sh > /tmp/install.log\npython3 -B /study.py']
   try:r=subprocess.run(opts,capture_output=True,timeout=100)
   except subprocess.TimeoutExpired:subprocess.run(['docker','rm','-f',cid],capture_output=True);raise
   assert r.returncode==0,r.stderr.decode(errors='replace')[-270:];rows=json.loads(r.stdout);assert len(rows)>0
   z=dict(hash=h,task=n,origin=label,rows=rows);write(f,json.dumps(z));bad=[(x['i'],x['status'],x['diagnostic']) for x in rows if x['status'] not in ('pass','limit')]
   print(time.strftime('%H:%M:%S'),n,label,len(rows),bad[:2],flush=True)
   if j is None and bad and dg(p)==h:
    prev=geth('probe',n,h);write(R/'probe'/(n+'.json'),json.dumps(dict(hash=h,ok=False,kind='repeated supported SQL batch mismatch',issues=[str(bad[:2])],previous=prev)))
 except Exception as e:write(w/(label+'.error'),str(e)[-330:])
def main():
 jobs=[];snap={};rng=random.Random(473);selected=Path('/app/output/tasks')
 for kf in (R/'studies').glob('s*/key.json'):
  for n,i in read(kf).items():
   h=i['hash'];p=kf.parent/'tasks'/n
   if read(R/'stats'/(n+'.json')).get('fam')!='sqlvm' or not p.is_dir():continue
   snap[n,h]=p
   for k in i.get('seeds',list(range(1,i['k']+1))):
    q=kf.parent/'out/run'/f'{n}--seed-{k}';r=read(q/'result.json')
    if r.get('category')=='resolved':jobs.append((4+rng.random(),p,h,'finished-'+str(k),dict(trajectory=str(q/'trajectory.json'))))
 for a in (R/'partial-replay').glob('*/*/*.json'):
  j=read(a);n=j.get('task');h=j.get('hash')
  if j.get('family')=='sqlvm' and j.get('state')=='passes_exact_original_verifier' and (n,h) in snap:jobs.append((4+rng.random(),snap[n,h],h,'partial-'+str(j['seed']),j))
 source_jobs={}
 for v,p,h,_,_ in jobs:source_jobs[p.name,h]=p
 for z in (R/'stats').glob('*.json'):
  st=read(z);n=z.stem;h=st.get('hash');p=R/'cand'/n
  if h and st.get('fam')=='sqlvm' and geth('adm',n,h).get('ok') and p.is_dir():source_jobs[n,h]=p
 for (n,h),p in source_jobs.items():jobs.append((rng.random()+2*(selected/n).is_dir(),p,h,'reference',None))
 with ThreadPoolExecutor(7) as ex:list(ex.map(lambda v:investigate(*v[1:]),sorted(jobs,reverse=True)))
if __name__=='__main__':main()
