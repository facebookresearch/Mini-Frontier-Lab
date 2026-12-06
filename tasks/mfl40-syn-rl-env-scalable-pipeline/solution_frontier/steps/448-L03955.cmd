cat > /tmp/lab/age_recheck.py <<'PY'
"""Repeat the official offline admission on a delayed stratified sample and time-sensitive calculations."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,random,re,os,sys,shutil,subprocess,json,hashlib
from pack import R,dg,write
from sample import read
D=R/'aged';D.mkdir(exist_ok=True);B=R/'age-batches';B.mkdir(exist_ok=True)
def run(group):
 b=B/str(time.time_ns());(b/'tasks').mkdir(parents=True);keys={}
 for _,n,h in group:
  p=R/'cand'/n;d=b/'tasks'/n
  try:shutil.copytree(p,d)
  except (FileNotFoundError,FileExistsError):continue
  if dg(d)!=h:shutil.rmtree(d);continue
  keys[n]=h
 if not keys:return
 write(b/'names','\n'.join(keys)+'\n')
 with (b/'run.log').open('w') as log:subprocess.run(['bash','/app/harness/check_tasks.sh',str(b/'tasks'),str(b/'names'),str(len(keys))],stdout=log,stderr=log)
 for n,h in keys.items():
  j=read(b/'check_results'/n/'task.json')
  if not j or j.get('task_sha256')!=h:continue
  good=j.get('admitted') and j.get('oracle')==[1,1] and j.get('nop')==[0,0] and j.get('regrade')==[1] and j.get('probes',{}).get('touch')==0
  write(D/(n+'.json'),json.dumps(dict(hash=h,ok=bool(good),oracle=j.get('oracle'),nop=j.get('nop'),regrade=j.get('regrade'),touch=j.get('probes'),errors=j.get('errors'),batch=b.name)))
  print(time.strftime('%H:%M:%S'),'delayed',n,bool(good),flush=True)
 shutil.rmtree(b/'tasks',ignore_errors=True)
def main():
 seen=set();pd=set();rng=random.Random(319)
 with ThreadPoolExecutor(2) as ex:
  while not (R/'AGE_STOP').exists():
   pd={f for f in pd if not f.done()}
   if len(pd)>=2:time.sleep(7);continue
   candidates=[]
   for f in (R/'adm').glob('*.json'):
    n=f.stem;ad=read(f);h=ad.get('hash');st=read(R/'stats'/f.name);p=R/'cand'/n
    if not h or not ad.get('ok') or st.get('hash')!=h or time.time()-f.stat().st_mtime<900 or (n,h) in seen or read(D/f.name).get('hash')==h or not p.is_dir():continue
    out=(Path('/app/output/tasks')/n).is_dir();fam=st.get('fam')
    if not out or len(list(D.glob('*.json')))>=150:continue
    try:
     q=(p/'solution/portable.py') if (p/'solution/portable.py').is_file() else (p/'solution/solve.sh')
     timing=bool(re.search(r'\b(?:time\.time\(|datetime\.now\(|date\.today\(|ZipFile\(|writestr\(|uuid4\(|os\.urandom\(|random\.shuffle\(|time\.localtime\()',q.read_text(errors='replace')))
    except:timing=False
    if not timing and int(h[:4],16)%7:continue
    candidates.append((rng.random()+3*timing+.5*(fam in ('archive','manual','repo')),n,h))
   a=sorted(candidates,reverse=True)[:4]
   if a:seen.update((n,h) for _,n,h in a);pd.add(ex.submit(run,a))
   time.sleep(5)
if __name__=='__main__':main()
PY
cat > /tmp/lab/validate_final.py <<'PY'
"""One compact read-only validation over the actual published tree, including modes and receipt hashes."""
from pathlib import Path
import re,sys,os,tomllib,json,hashlib,collections,time,subprocess
from pack import R,dg
from sample import read
from select_rules import qverdict,duplicates
from author import deny
O=Path('/app/output/tasks');LOG=Path('/var/log/rsi/research')
def check():
 names=sorted(p for p in O.iterdir() if p.is_dir());assert 0<len(names)<=400
 bases={s.split()[0] for s in Path('/app/substrate/bases.txt').read_text().splitlines() if s.strip()};dups=duplicates();cores={};issues=[];sizes=[];counts=[];has=collections.Counter();ts=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())
 for p in names:
  n=p.name;h=dg(p);st=read(R/'stats'/(n+'.json'));ad=read(R/'adm'/(n+'.json'));g=ad.get('ok') and ad.get('hash')==h and ad.get('oracle')==[1,1] and ad.get('nop')==[0,0] and ad.get('regrade')==[1] and ad.get('touch',{}).get('touch')==0
  if not g:issues.append((n,'missing or mismatched admission'))
  has['exact_admission']+=int(bool(g))
  fs=[q for q in p.rglob('*') if q.is_file()];size=sum(q.stat().st_size for q in fs);sizes.append(size);counts.append(len(fs))
  if size>5_000_000 or len(fs)>200:issues.append((n,'folder size/count'))
  if any(x.is_symlink() for x in p.rglob('*')):issues.append((n,'unexpected package symlink'))
  for req in ('instruction.md','task.toml','environment/Dockerfile','solution/solve.sh','tests/test.sh'):
   f=p/req
   if not f.is_file() or not f.stat().st_size:issues.append((n,'required '+req))
   if req.endswith('.sh') and not (f.stat().st_mode & 0o111):issues.append((n,'not executable: '+req))
  cfg=tomllib.loads((p/'task.toml').read_text());env=cfg['environment']
  if cfg['agent']['timeout_sec']>14400 or cfg['verifier']['timeout_sec']>14400 or env.get('cpus',1)>4 or env.get('memory_mb',1024)>16384 or env.get('gpus',0)!=0:issues.append((n,'resource caps'))
  docker=(p/'environment/Dockerfile').read_text()
  froms=re.findall(r'(?im)^FROM\s+(\S+)',docker)
  if len(froms)!=1 or froms[0] not in bases:issues.append((n,'invalid base'))
  for l in docker.splitlines():
   if re.search(r'\bpip(?:3)?\s+install\b',l):
    tail=re.split(r'\bpip(?:3)?\s+install\s+',l,1)[1]
    for pkg in tail.split():
     if re.match(r'[A-Za-z0-9]',pkg) and '==' not in pkg:issues.append((n,'unversioned Python dependency '+pkg))
  if deny.search(n+' '+str(read(R/'work'/(n+'.info')).get('idea',''))):issues.append((n,'excluded topic'))
  core=st.get('core',n);c=dups.get(core,core)
  if c in cores:issues.append((n,'same known core as '+cores[c]))
  cores[c]=n
  q,_,_=qverdict(n,h);has['reviewed_positive']+=q is True;has['reviewed_negative']+=q is False
  if q is False:issues.append((n,'known adverse specification/public demo receipt'))
  v=read(R/'probe'/(n+'.json'));aged=read(R/'aged'/(n+'.json'))
  if v.get('hash')==h and v.get('ok') is False or aged.get('hash')==h and aged.get('ok') is False:issues.append((n,'negative execution receipt'))
  has['fresh_or_differential']+=v.get('hash')==h and v.get('ok') is True;has['delayed_full_admission']+=aged.get('hash')==h and aged.get('ok') is True
 proc=subprocess.run(['python3','/opt/rsi/check_submission.py'],capture_output=True,text=True,timeout=90);lines=proc.stdout.splitlines()
 try:fmt=json.loads(lines[-1])
 except:fmt={'returncode':proc.returncode,'tail':lines[-1:]};issues.append(('submission','format command missing report'))
 if fmt.get('format_ok')!=len(names) or fmt.get('ignored_beyond_cap',0):issues.append(('submission','format count mismatch'))
 v=dict(utc=ts,folders=len(names),format=fmt,checks=dict(has),largest_bytes=max(sizes),largest_file_count=max(counts),known_distinct_cores=len(cores),issues=issues)
 print(json.dumps(v),flush=True)
 if 'save' in sys.argv:(LOG/'final-validation.json').write_text(json.dumps(v,indent=2)+'\n')
 return v
if __name__=='__main__':
 d=check();sys.exit(1 if d['issues'] else 0)
PY
cd /tmp/lab && python3 -u age_recheck.py > logs/age-recheck 2>&1