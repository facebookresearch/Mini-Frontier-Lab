"""Capture explanatory runs of an arbitrary deterministic file-based CLI using only its actual interface."""
import base64,hashlib,json,os,subprocess,sys,tempfile,shutil,random
from pathlib import Path
sys.path.insert(0,'/cases')
from cases import cases
def b(x):
 if isinstance(x,str):return x.encode()
 if isinstance(x,(bytearray,bytes,memoryview)):return bytes(x)
 raise ValueError('non-text/bytes case input')
def safe(p):
 q=Path(p)
 if q.is_absolute() or '..' in q.parts or not q.parts:raise ValueError('unsafe fixture path')
 return q
def encode(v):return base64.b64encode(b(v)).decode()
def value(v):
 try:return ('json',json.loads(v))
 except:pass
 try:
  t=v.decode()
  if '\x00' not in t:return ('text',t.rstrip('\n'))
 except:pass
 return ('bytes',{'size':len(v),'sha256':hashlib.sha256(v).hexdigest()})
def tree(root):return {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file() and not p.is_symlink()}
def go():
 random.seed(938471);examples=[];distinct=set();success=0;total=0
 for i,fi in enumerate(cases()):
  if i>130:raise ValueError('case cap')
  fs=fi.get('files',{});steps=fi['steps'];total+=1
  fn={'files':{p:encode(w) for p,w in fs.items()},'steps':[]};outputs=[];trace=[];oks=0
  with tempfile.TemporaryDirectory(dir='/tmp') as t:
   root=Path(t);os.chown(root,65534,65534)
   for n,d in fs.items():
    f=root/safe(n);f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b(d))
    for pp in [f,*f.parents]:
     if pp==root:break
     os.chown(pp,65534,65534)
   for step in steps:
    args=step.get('args',[]);stdin=b(step.get('stdin',''));before=tree(root)
    r=subprocess.run([sys.executable,'-B','/program/legacy.py',*args],cwd=root,input=stdin,capture_output=True,timeout=12,user=65534,group=65534,extra_groups=(),env={'PATH':'/usr/local/bin:/bin:/usr/bin','HOME':t,'TZ':'UTC','LC_ALL':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1','PYTHONHASHSEED':'0'})
    after=tree(root);mode,out=value(r.stdout);sc=dict(args=args,stdin=encode(stdin),out=mode,check={},rc=r.returncode);obs={'stdout':out}
    for k,v in after.items():
     if before.get(k)!=v:sc['check'][k],obs[k]=value(v)
    for k in before.keys()-after.keys():sc['check'][k]='absent';obs[k]=None
    fn['steps'].append(sc);outputs.append(obs);trace.append([r.returncode,obs]);oks+=int(r.returncode==0)
  if oks:success+=1
  distinct.add(hashlib.sha256(json.dumps(trace,sort_keys=True,allow_nan=False).encode()).hexdigest())
  if len(examples)<4 and len(json.dumps(fn))+len(json.dumps(outputs))<330000:examples.append([fn,outputs])
 if len(examples)<2 or total<8 or success<5 or len(distinct)<4:raise ValueError(f'insufficient explanatory/useful cases: {len(examples)}/{total}/{success}/{len(distinct)}')
 print(json.dumps(dict(examples=examples,cases=total,distinct=len(distinct),successful=success),ensure_ascii=True,allow_nan=False))
if __name__=='__main__':go()
