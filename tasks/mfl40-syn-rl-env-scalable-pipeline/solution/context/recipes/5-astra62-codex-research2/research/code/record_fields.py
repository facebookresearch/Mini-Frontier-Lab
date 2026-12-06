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
