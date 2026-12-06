cat > /tmp/lab/blind.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,re,random,time,sys,subprocess,os,tempfile,shutil,gzip,traceback,hashlib
from pack import R,dg,write
from sample import read,stats
from api import chat
B=R/'blind';B.mkdir(exist_ok=True)
def entry(f,n):
 if f.startswith('field-'):f=f[6:]
 if f in ('bank','mathbank'):f='inv'
 return {'manual':'/usr/local/bin/'+n,'inv':'/work/recover.py','opt':'/work/recover.py','sql':'/work/report.sql','fast':'/work/compute.py','codec':'/work/decode.py','xslt':'/work/transform.xsl','ps':'/work/filter.ps','rpc':'/work/client.py','compile':'/work/compile.py','jq':'/work/filter.jq','sqlvm':'/work/report.sql','bridge':'/work/convert.py'}.get(f)
def public(p):
 allfiles=sorted((p/'environment/work').rglob('*'));out=[(p/'instruction.md').read_text()]
 for f in allfiles:
  if not f.is_file():continue
  if f.suffix=='.gz':
   try:
    with gzip.open(f,'rt') as g:s=g.read(1000)+' ... (preview)'
   except:s='(compressed data)'
  else:
   try:s=f.read_text()
   except:s='(binary, hex prefix) '+f.read_bytes()[:90].hex()
  cap=32500 if f.suffix in ('.py','.sql','.md') else 1600
  out.append('=== /work/'+str(f.relative_to(p/'environment/work'))+' ===\n'+s[:cap]+(' ...' if len(s)>cap else ''))
 return '\n\n'.join(out)[:120000]
def code(s,ent):
 typ='py' if ent.endswith('.py') or ent.startswith('/usr/local/bin') else Path(ent).suffix[1:]
 blocks=re.findall(r'```[^\n]*\n(.*?)\n[ \t]*```',s,re.S)
 if blocks:s=max(blocks,key=len)
 else:
  if '=== PROGRAM ===' in s:s=s.rsplit('=== PROGRAM ===',1)[1]
  if typ=='py' and '\n#!' in s:s=s[s.index('\n#!')+1:]
 s=s.strip()+'\n'
 if typ=='py':
  compile(s,'blind.py','exec')
  if ent.startswith('/usr/local/bin/') and not s.startswith('#!'):s='#!/usr/bin/env python3\n'+s
 if len(s)<48:raise ValueError('short submission')
 return s
def probe(p,answer,ent,store='blind'):
 h=dg(p/'environment');img='rsi-task-'+h[:24]+':v1'
 with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='compare-') as d:
  td=Path(d);a=td/'answer';write(a,answer,0o755)
  ts=td/'tests';shutil.copytree(p/'tests',ts);ts.chmod(0o700);logs=td/'logs';logs.mkdir()
  name='compare-'+p.name[:45]+'-'+os.urandom(4).hex()
  cmd=['docker','run','--rm','--name',name,'--network','none','--memory','3g','--cpus','1.2','--pids-limit','256','--tmpfs','/tmp:rw,exec,mode=1777,size=500m','-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','-v',f'{ts}:/tests:ro','-v',f'{logs}:/logs:rw','-v',f'{a}:{ent}:ro',img,'bash','/tests/test.sh']
  try:r=subprocess.run(cmd,capture_output=True,timeout=160)
  except subprocess.TimeoutExpired:
   subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=30);return 'open','screen exceeded 160s, no determination'
  try:reward=(logs/'verifier/reward.txt').read_text().strip();assert reward in ('1','0')
  except:raise RuntimeError('no reward '+r.stderr.decode(errors='replace')[-500:])
  return ('pass' if reward=='1' else 'fail'),(r.stdout+r.stderr).decode(errors='replace')[-2800:]
def one(p,st):
 n=p.name;h=st['hash'];ent=entry(st['fam'],n);t=time.time();path=B/n;path.mkdir(exist_ok=True)
 state='invalid';err=''
 try:
  if (path/(h+'.code')).exists():ans=(path/(h+'.code')).read_text()
  else:
   s,reason,u,_=chat([dict(role='system',content='You are a careful senior engineer completing the supplied terminal task in one response from the user-visible material. Produce the COMPLETE contents of '+ent+' only, no markdown commentary or shell wrapper. It must implement the actual interface. Think through all branch interactions; use only what the image provides. If it is a Python executable, include the entry point and shebang. Do not rely on guessing fixtures or reading verifier files.'),dict(role='user',content=public(p))],'d',17500,.45,True,budget=4950)
   if reason!='stop':raise ValueError('response '+reason)
   ans=code(s,ent);write(path/(h+'.code'),ans)
  state,err=probe(p,ans,ent)
 except Exception as e:err=str(e)[-1400:]
 write(path/(h+'.json'),json.dumps(dict(hash=h,state=state,elapsed=round(time.time()-t),evidence=err)))
 print(time.strftime('%H:%M:%S'),n,state,flush=True)
def main():
 pend={};rng=random.Random(636)
 with ThreadPoolExecutor(60) as ex:
  while not (R/'BLIND_STOP').exists():
   pend={k:v for k,v in pend.items() if not v.done()};real=stats();opts=[]
   for f in (R/'stats').glob('*.json'):
    st=read(f);h=st.get('hash');n=f.stem;fam=st.get('fam');p=R/'cand'/n
    if not h or n in pend or (B/n/(h+'.json')).exists() or not p.exists() or not entry(fam,n):continue
    if not read(R/'adm'/f.name).get('ok') or read(R/'adm'/f.name).get('hash')!=h:continue
    if fam in ('codec','inv','bank','mathbank','fast','opt','sql','xslt') and int(h[:2],16)>65:continue
    prior=real.get((n,h),[])
    opts.append((rng.random()+(.5 if fam=='manual' else 0),n,p,st))
   opts.sort(reverse=True)
   for _,n,p,st in opts[:max(0,60-len(pend))]:pend[n]=ex.submit(one,p,st)
   time.sleep(4)
if __name__=='__main__':main()
PY
rg -n 'tag =' /app/harness/harness_ext/substrate_backend.py
cd /tmp/lab && python3 -u blind.py > logs/blind 2>&1