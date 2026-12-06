"""Record and replay public commissioning workflows with controlled changes to the input."""
from pathlib import Path
import sys,os,tempfile,subprocess,shutil,shlex,re,hashlib,base64,copy,json
W=Path('/work')
def enc(b):
 try:
  s=b.decode();assert '\x00' not in s
  return {'utf8':s}
 except Exception:return {'base64':base64.b64encode(b).decode('ascii')}
def raw(z):return z['utf8'].encode() if 'utf8' in z else base64.b64decode(z['base64'])
def short(b):
 if len(b)<=1200:return enc(b)
 return {'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'first_100_bytes':enc(b[:100])}
def tree(d):
 ans={}
 for f in sorted(d.rglob('*')):
  k=f.relative_to(d).as_posix()
  if f.is_symlink():ans[k]=('link',os.readlink(f))
  elif f.is_dir():ans[k]=('directory',)
  elif f.is_file():
   b=f.read_bytes();assert len(b)<2500000;ans[k]=('file',short(b))
 return ans
def observe(r):
 exe=r['tool'];assert Path(exe).parent==W/'archive'
 with tempfile.TemporaryDirectory() as wd:
  d=Path(wd);root=os.getuid()==0
  if root:os.chown(d,65534,65534)
  for name,encoded in r['files'].items():
   f=Path(name);assert not f.is_absolute() and '..' not in f.parts
   p=d/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw(encoded))
   if root:
    for v in [p,*p.parents]:
     if v==d:break
     os.chown(v,65534,65534)
  obs=[]
  for s in r['calls']:
   before=tree(d);opts=dict(user=65534,group=65534,extra_groups=()) if root else {}
   t=subprocess.run([exe,*s['args']],cwd=d,input=raw(s['stdin']),capture_output=True,timeout=6,env={'LC_ALL':'C.UTF-8','TZ':'UTC','PYTHONHASHSEED':'0','PYTHONDONTWRITEBYTECODE':'1','HOME':wd,'PATH':'/usr/local/bin:/usr/bin:/bin'},**opts)
   assert len(t.stdout)<1000000;after=tree(d);delta={k:v for k,v in after.items() if before.get(k)!=v};removed=sorted(before.keys()-after.keys())
   obs.append(dict(exit=t.returncode,stdout=short(t.stdout),changed=delta,removed=removed))
  return json.loads(json.dumps(obs))
def extract(doc):
 src=doc.read_text();block=re.search(r'```sh\n(.*?)\n```',src,re.S)[1];fs={}
 cp=re.search(r'cp -R (/work/[^\s]+?)/\. ',block)
 if cp:
  d=Path(cp[1]);assert d.is_dir()
  fs={q.relative_to(d).as_posix():enc(q.read_bytes()) for q in d.rglob('*') if q.is_file() and not q.is_symlink()}
 lines=[shlex.split(l) for l in block.splitlines() if l.startswith('/work/archive/')]
 assert lines;tool=lines[0][0];calls=[]
 for cmd in lines:
  assert cmd.pop(0)==tool;stdin={'utf8':''}
  if '<' in cmd:
   i=cmd.index('<');assert i+2==len(cmd);stdin=enc(Path(cmd[-1]).read_bytes());cmd=cmd[:i]
  calls.append(dict(args=cmd,stdin=stdin))
 return dict(tool=tool,files=fs,calls=calls)
def changed(j,path=()):
 if isinstance(j,dict):
  for k,v in j.items():
   for x,why in changed(v,path+(k,)):
    yield {**j,k:x},why
 elif isinstance(j,list):
  if len(j)>=2 and j[0]!=j[1]:
   yield [j[1],j[0],*j[2:]],'swap the first two elements at '+json.dumps(path)
  if len(j)>=2:yield j[:-1],'omit the final element at '+json.dumps(path)
  if j:yield [*j,copy.deepcopy(j[-1])],'repeat the final element at '+json.dumps(path)
  for i,v in enumerate(j[:4]):
   for x,why in changed(v,path+(i,)):
    yield j[:i]+[x]+j[i+1:],why
 elif type(j)==int and abs(j)<100000:
  yield j+1,'set '+json.dumps(path)+' from '+str(j)+' to '+str(j+1)
 elif type(j)==bool:yield not j,'invert the Boolean at '+json.dumps(path)
def variants(r):
 for name,z in [(k,v) for k,v in r['files'].items()]+[(i,s['stdin']) for i,s in enumerate(r['calls'])]:
  b=raw(z)
  if not b or len(b)>14000:continue
  arr=[]
  try:
   j=json.loads(b)
   for x,why in changed(j):
    arr.append((json.dumps(x,ensure_ascii=False).encode()+b'\n',why))
    if len(arr)>=12:break
  except Exception:
   if b.count(b'\n')>=2:
    lines=b.splitlines(keepends=True)
    if lines[0]!=lines[1]:arr.append((b''.join([lines[1],lines[0],*lines[2:]]),'exchange the first and second physical lines'))
    arr.append((b''.join(lines[:-1]),'remove the last physical line'))
    arr.append((b''.join(lines+lines[-1:]),'repeat the last physical line'))
  for val,why in arr:
   g=copy.deepcopy(r)
   if isinstance(name,str):g['files'][name]=enc(val);label='file '+name
   else:g['calls'][name]['stdin']=enc(val);label='standard input, command '+str(name+1)
   yield g,label+': '+why
def make():
 selected=[];seen=set();orig=0
 for doc in sorted(W.rglob('EXAMPLE.md')):
  try:r=extract(doc);bs=observe(r)
  except Exception:continue
  if not bs or any(s['exit']!=0 for s in bs):continue
  found=0
  for i,(g,why) in enumerate(variants(r)):
   if i>=24:break
   try:o=observe(g)
   except Exception:continue
   if o==bs or any(s['exit']!=0 for s in o):continue
   key=json.dumps(o,sort_keys=True)
   if key in seen or len(json.dumps(g))+len(key)>120000 or o!=observe(g):continue
   if not found:
    if bs!=observe(r):break
    selected.append(dict(source=str(doc),change='original public example',**r,observed=bs));orig+=1
   selected.append(dict(source=str(doc),change=why,**g,observed=o));seen.add(key);found+=1
   if found>=2:break
  if len(seen)>=4:break
 assert len(seen)>=2,('distinct changed outcomes',len(seen))
 print(json.dumps({'records':selected,'distinct_changes':len(seen),'baselines':orig},allow_nan=False))
def replay(args):
 book=json.loads(Path(args[0]).read_text());rows=book['records']
 ids=[int(args[1])] if len(args)>1 else range(1,len(rows)+1)
 for i in ids:
  r=rows[i-1];o=observe(r);print(json.dumps({'record':i,'agrees':o==r['observed'],'observed':o},ensure_ascii=False))
  if o!=r['observed']:raise SystemExit(1)
if __name__=='__main__':
 if sys.argv[1:] == ['--collect']:make()
 else:replay(sys.argv[1:])
