cat > /tmp/lab/record_fields.py <<'PY'
"""Convert malformed but meaningful authored case descriptions into demonstrably successful bounded field transactions."""
import os,sys,json,base64,gzip,tempfile,random,shutil,subprocess,hashlib,re,traceback
from pathlib import Path
sys.path.insert(0,'/cases');from cases import cases
prog=os.environ['FIELD_TOOL'];out=Path('/out')
def payload(x,mode):
 if x is None:return b''
 if isinstance(x,str):return x.encode()
 if isinstance(x,(bytes,bytearray,memoryview)):return bytes(x)
 if isinstance(x,list) and mode and all(type(v)==int and 0<=v<=255 for v in x):return bytes(x)
 return json.dumps(x,ensure_ascii=True,allow_nan=False,separators=(',',':')).encode()
def safe(k):
 p=Path(k);assert not p.is_absolute() and '..' not in p.parts and p.parts and len(str(p))<260;return p
def encode(x):return base64.b64encode(x).decode()
def sig(x):return hashlib.sha256(x).hexdigest()
def check(f,mode):
 fs={str(safe(a)):payload(b,mode) for a,b in f.get('files',{}).items()}; ss=[];effects=[]
 if sum(map(len,fs.values()))>1200000:return
 for s in f['steps']:
  a=s.get('args',[])
  if not isinstance(a,list) or any(not isinstance(v,(str,int)) for v in a):return
  a=list(map(str,a))
  if a and (a[0] in (prog,'./'+prog,'/usr/local/bin/'+prog,'/work/'+prog) or a[0]=='legacy.py'):a=a[1:]
  if a and a[0] in ('python3','python') and len(a)>1 and a[1].rsplit('/',1)[-1] in (prog,'legacy.py'):a=a[2:]
  ss.append((a,payload(s.get('stdin',''),mode)))
 if not ss or len(ss)>16:return
 with tempfile.TemporaryDirectory(dir='/tmp') as td:
  wd=Path(td);os.chown(wd,65534,65534)
  for a,b in fs.items():
   p=wd/a;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
   for v in [p,*p.parents]:
    if v==wd:break
    os.chown(v,65534,65534)
  original={a:sig(b) for a,b in fs.items()}
  for args,stdin in ss:
   try:r=subprocess.run([sys.executable,'-B','/usr/local/bin/'+prog,*args],input=stdin,cwd=wd,capture_output=True,timeout=5,user=65534,group=65534,extra_groups=(),env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':td,'TZ':'UTC','LC_ALL':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1','PYTHONHASHSEED':'0'})
   except subprocess.TimeoutExpired:return
   if r.returncode!=0:return
   changes=[]
   for p in wd.rglob('*'):
    if p.is_file() and not p.is_symlink():
     if p.stat().st_size>2600000:return
     a=str(p.relative_to(wd));v=sig(p.read_bytes())
     if a not in original or original[a]!=v:changes.append((a,v))
   gone=[a for a in original if not(wd/a).exists()]
   effects.append((sig(r.stdout),sorted(changes),sorted(gone)))
  if all(s==sig(b'') and not ch and not gone for s,ch,gone in effects):return
 return {'name':str(f.get('name','field'))[:120],'files':{k:encode(v) for k,v in fs.items()},'steps':[{'args':a,'stdin':encode(b)} for a,b in ss]},sig(repr(effects).encode())
def main():
 random.seed(938471);seen=set();records=[];start=os.times();bad=0;why='';it=iter(cases())
 for i in range(150):
  try:f=next(it)
  except StopIteration:break
  except Exception as e:why=str(e)[:180];break
  if not isinstance(f,dict):continue
  for mode in (0,1):
   try:result=check(f,mode)
   except Exception as e:result=None;why=str(e)[:180]
   if not result:continue
   rec,h=result
   if h not in seen:seen.add(h);records.append(rec)
   break
  else:bad+=1
  if len(records)>=48:break
 assert len(records)>=9,('distinct successful transactions',len(records),'failed transactions',bad,why)
 # Start with relatively compact, genuinely successful examples. Keep different subcommands and multi-step operations.
 records.sort(key=lambda v:(len(json.dumps(v))>35000,len(json.dumps(v))))
 bins={};order=[]
 for j,r in enumerate(records):
  tag=tuple((s['args'] or [''])[0] for s in r['steps'])
  if tag not in bins:bins[tag]=j;order.append(j)
 ranks=order[:4]+[i for i in range(len(records)) if i not in order[:4]];records=[records[i] for i in ranks]
 packed=base64.b64encode(gzip.compress(json.dumps(records,separators=(',',':')).encode(),mtime=0)).decode()
 assert len(packed)<1400000,'frozen inputs too large'
 module='"""Captured field inputs and invocations; old executable and deployed implementation are run independently."""\nimport json,gzip,base64\n_DATA='+repr(packed)+'''
def cases():
    for r in json.loads(gzip.decompress(base64.b64decode(_DATA))):
        yield {'name':r['name'],'files':{k:base64.b64decode(v) for k,v in r['files'].items()},'steps':[{'args':s['args'],'stdin':base64.b64decode(s['stdin'])} for s in r['steps']]}
'''
 (out/'cases.py').write_text(module);(out/'metric.json').write_text(json.dumps(dict(unique_success=len(records),skipped=bad,shapes=len(bins),bytes=len(packed))))
if __name__=='__main__':main()
PY
cat > /tmp/lab/repair_fields.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time,os,sys,random,subprocess,tempfile,shutil,hashlib,traceback
from pack import R,write
from sample import read
from api import chat
from modwrite import code
from author import deny
D=R/'field-repair';D.mkdir(exist_ok=True)
def salvage(w,stamp):
 n=w.name;q=D/n;q.mkdir(exist_ok=True)
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   t=Path(td);o=t/'out';o.mkdir();cid='field-'+os.urandom(5).hex()
   cmd=['docker','run','--rm','--name',cid,'--network','none','--cpus','1','--memory','1g','--pids-limit','96','--read-only','--tmpfs','/tmp:rw,exec,size=180m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-e','FIELD_TOOL='+n,'-v',str(w/'program.py')+':/usr/local/bin/'+n+':ro','-v',str(w/'cases.py')+':/cases/cases.py:ro','-v',str(o)+':/out:rw','-v',str(R/'record_fields.py')+':/records.py:ro','python:3.12-slim-bookworm','python3','-B','/records.py']
   try:r=subprocess.run(cmd,capture_output=True,timeout=135)
   except subprocess.TimeoutExpired:subprocess.run(['docker','rm','-f',cid],capture_output=True);raise ValueError('case extraction exceeded cap')
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-700:])
   if (w/'cases.py').stat().st_mtime_ns!=stamp or (R/'legacy_parents'/n).exists() or (R/'cand'/n).is_dir():return
   orig=(w/'cases.py').read_bytes();new=(o/'cases.py').read_bytes();assert orig!=new
   h=hashlib.sha256(orig).hexdigest();(q/(h+'.before')).write_bytes(orig);v=read(o/'metric.json');write(q/'metric.json',json.dumps(v))
   f=w/'cases.updated';f.write_bytes(new);f.replace(w/'cases.py');print(time.strftime('%H:%M:%S'),'field record recovery',n,v,flush=True)
 except Exception as e:write(q/'error',str(e)[-900:]);print('no valid crop',n,str(e).replace('\n',' ')[-160:],flush=True)
def fix(w):
 n=w.name;q=D/n;orig=(w/'cases.py').read_text();prog=(w/'program.py').read_text()
 try:
  prompt=(R/'prompts/archive-cases').read_text()+'\nThe supplied earlier corpus failed actual unprivileged execution. Repair the root causes, using the real program below. Make all args exclude the executable name. Return working Python cases() source only. No imports from the application, no filesystem or process operations in the generator. It may construct valid binary inputs in memory. Start with two small valid but meaningful cases (under 18KB each), then varied substantive interactions. Include at least 14 different successful workflows and some meaningful boundary behavior. Do not include golden results.'
  msg='Actual application:\n'+prog+'\nEarlier fixture module:\n'+orig[:28000]+'\nObserved capture problem:\n'+(q/'error').read_text()+'\nMore evidence:\n'+(w/'error').read_text()[-1200:]
  s,*_=chat([dict(role='system',content=prompt),dict(role='user',content=msg)],'d',10600,.36,False);c=code(s,'cases');assert c and len(c)>1200
  if (R/'legacy_parents'/n).is_dir() or (R/'cand'/n).is_dir() or (w/'cases.py').read_text()!=orig:return
  write(q/'older-fixtures.py',orig);write(w/'cases.casefix',c);(w/'cases.casefix').replace(w/'cases.py');print(time.strftime('%H:%M:%S'),'field author repaired',n,flush=True)
 except Exception as e:print('field author inconclusive',n,str(e)[:100],flush=True)
def main():
 handled=set();written=set();pd={};au={};rng=random.Random(4713)
 with ThreadPoolExecutor(7) as dx,ThreadPoolExecutor(20) as ax:
  while not (R/'FIELDREPAIR_STOP').exists():
   pd={k:f for k,f in pd.items() if not f.done()};au={k:f for k,f in au.items() if not f.done()};ops=[];fixes=[]
   for f in (R/'legacy_write').glob('*/error'):
    w=f.parent;n=w.name;q=D/n
    if not (w/'cases.py').is_file() or (R/'legacy_parents'/n).is_dir() or (R/'cand'/n).is_dir() or deny.search(n) or n in pd or n in au or (q/'metric.json').is_file():continue
    mt=(w/'cases.py').stat().st_mtime_ns;tag=n,mt
    if tag not in handled:ops.append((rng.random(),w,mt))
    elif n not in written and (q/'error').is_file():fixes.append((rng.random(),w))
   for _,w,mt in sorted(ops)[:max(0,7-len(pd))]:handled.add((w.name,mt));pd[w.name]=dx.submit(salvage,w,mt)
   for _,w in sorted(fixes)[:max(0,20-len(au))]:written.add(w.name);au[w.name]=ax.submit(fix,w)
   time.sleep(5)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
p=Path('harvest_demo.py');s=p.read_text().replace('len(json.dumps(fn))+len(json.dumps(outputs))<42000','len(json.dumps(fn))+len(json.dumps(outputs))<330000');p.write_text(s)
p=Path('select_rules.py');s=p.read_text().replace("'repo':.66","'repo':.66,'campaign-long':.68")
s=s.replace("if st.get('archive_docs'):odds+=.13", """if fam=='campaign':
   control=geth('control-probe',n,h)
   if control.get('total') and control['solved']==control['total']:
    peak=max((r.get('calls',0) for r in control['records']),default=0);odds-=3.1 if peak<1800 else 1.65
   elif control.get('solved',0)>=6:odds-=.9
  if fam=='campaign-long' and st.get('dfs_failed',0)>=2:odds+=.42
  if st.get('archive_docs'):odds+=.13""")
p.write_text(s)
PY
python3 -u repair_fields.py > logs/field-fix 2>&1