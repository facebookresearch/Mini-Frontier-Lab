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
 bases={s.split()[0] for s in Path('/app/substrate/bases.txt').read_text().splitlines() if s.strip()};dups=duplicates();cores={};editions=[];official=[];intake={};issues=[];sizes=[];counts=[];has=collections.Counter();ts=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())
 for p in names:
  n=p.name;h=dg(p);editions.append((n,h));st=read(R/'stats'/(n+'.json'));ad=read(R/'adm'/(n+'.json'));g=ad.get('ok') and ad.get('hash')==h and ad.get('oracle')==[1,1] and ad.get('nop')==[0,0] and ad.get('regrade')==[1] and ad.get('touch',{}).get('touch')==0
  if not g:issues.append((n,'missing or mismatched admission'))
  has['exact_admission']+=int(bool(g))
  base=R/'checks'/str(ad.get('batch',''))/'check_results';raw=read(base/n/'task.json');form=base/'format.jsonl'
  if form not in intake:
   try:intake[form]={j['task']:j['errors'] for line in form.read_text().splitlines() if line.strip() for j in [json.loads(line)]}
   except (OSError,ValueError,KeyError):intake[form]={}
  rg=(raw.get('task')==n and raw.get('task_sha256')==h and raw.get('admitted') is True and raw.get('oracle')==[1,1] and raw.get('nop')==[0,0] and raw.get('regrade')==[1] and raw.get('probes',{}).get('touch')==0 and raw.get('probe_pass')==[] and raw.get('errors')==[] and raw.get('infra_error') is False and raw.get('oracle_exit_codes')==[0,0] and intake[form].get(n)==[])
  if not rg:issues.append((n,'no independent original mechanical report matching all observed results'))
  has['original_harness_reports']+=bool(rg);official.append({'batch':ad.get('batch'),'format_errors':intake[form].get(n),'report':raw})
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
  scope=read(R/'scope'/(n+'.json'))
  if v.get('hash')==h and v.get('ok') is False or aged.get('hash')==h and aged.get('ok') is False or scope.get('hash')==h and scope.get('ok') is False:issues.append((n,'negative execution receipt'))
  has['fresh_or_differential']+=v.get('hash')==h and v.get('ok') is True;has['delayed_full_admission']+=aged.get('hash')==h and aged.get('ok') is True
 proc=subprocess.run(['python3','/opt/rsi/check_submission.py'],capture_output=True,text=True,timeout=90);lines=proc.stdout.splitlines()
 try:fmt=json.loads(lines[-1])
 except:fmt={'returncode':proc.returncode,'tail':lines[-1:]};issues.append(('submission','format command missing report'))
 if fmt.get('format_ok')!=len(names) or fmt.get('ignored_beyond_cap',0):issues.append(('submission','format count mismatch'))
 v=dict(utc=ts,folders=len(names),portfolio_sha256=hashlib.sha256(''.join(n+'\t'+h+'\n' for n,h in editions).encode()).hexdigest(),portfolio_hash_algorithm='SHA-256 of sorted task name, TAB, exact harness task hash, LF; UTF-8',format=fmt,checks=dict(has),largest_bytes=max(sizes),largest_file_count=max(counts),known_distinct_cores=len(cores),issues=issues)
 print(json.dumps(v),flush=True)
 if 'save' in sys.argv:
  (LOG/'final-validation.json').write_text(json.dumps(v,indent=2)+'\n')
  (LOG/'frozen-harness.jsonl').write_text(''.join(json.dumps(row,sort_keys=True)+'\n' for row in official))
 return v
if __name__=='__main__':
 d=check();sys.exit(1 if d['issues'] else 0)
