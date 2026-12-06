"""Replay the actual public worked instructions without relying on hidden cases or their indexing."""
from pathlib import Path
import json,os,re,shlex,shutil,subprocess,tempfile,hashlib
W=Path('/work')
def take(kind,b):
 if kind=='JSON value':return json.loads(b)
 if kind=='one JSON value per line':return [json.loads(x) for x in b.splitlines() if x.strip()]
 return b.decode().rstrip('\n')
def check(doc):
 src=doc.read_text();block=re.search(r'```sh\n(.*?)\n```',src,re.S)
 assert block,'missing public shell block'
 text=block[1];cmds=[shlex.split(l) for l in text.splitlines() if l.startswith('/work/archive/') or l.startswith('/usr/local/bin/')]
 sections=re.split(r'(?m)^## Invocation \d+\n',src)[1:]
 assert len(cmds)==len(sections)>0,'published invocation/observation count'
 seen=0;issues=[];edits=[]
 with tempfile.TemporaryDirectory() as d:
  root=Path(d);os.chown(d,65534,65534)
  match=re.search(r'cp -R (/work/[^\s]+?)/\. ',text)
  if match:
   fld=Path(match[1])
   if not fld.is_dir():
    if fld.name=='example' and not list(doc.parent.glob('example*')):issues.append('published copy source missing: '+str(fld))
    else:issues.append('cannot copy '+str(fld))
   else:
    for s in fld.rglob('*'):
     x=root/s.relative_to(fld)
     if s.is_dir():x.mkdir(exist_ok=True)
     else:x.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(s,x)
     os.chown(x,65534,65534)
  for idx,(args,b) in enumerate(zip(cmds,sections),1):
   stdin=b''
   if '<' in args:
    k=args.index('<');assert k+2==len(args)
    inp=Path(args[-1]);assert inp.is_file(),'missing documented stdin '+str(inp);stdin=inp.read_bytes();args=args[:k]
   r=subprocess.run(args,cwd=d,input=stdin,capture_output=True,user=65534,group=65534,extra_groups=(),timeout=25,env={'PATH':'/usr/local/bin:/usr/bin:/bin','LC_ALL':'C.UTF-8','TZ':'UTC','PYTHONHASHSEED':'0','PYTHONDONTWRITEBYTECODE':'1','HOME':d})
   rc=int(re.search(r'Expected exit status (-?\d+)\.',b)[1])
   if r.returncode!=rc:issues.append(f'invocation {idx}: actual exit {r.returncode}, documented {rc}');continue
   for m in re.finditer(r'(?m)^(Standard output|File `([^`]+)`)(?: \((JSON value|text|one JSON value per line)\)\n\n```\n(.*?)\n```| consists of (\d+) bytes with SHA-256 `([0-9a-f]{64})`\.| should be absent\.)',b,re.S):
    label,name,kind,body,size,sha=m.groups();seen+=1
    f=root/name if name else None
    if f and not kind and not size:
     if f.exists():issues.append(f'{idx}: {label} should be absent')
     continue
    if f and not f.is_file():issues.append(f'{idx}: {label} advertised but missing');continue
    data=f.read_bytes() if f else r.stdout
    if size:
     if (len(data),hashlib.sha256(data).hexdigest())!=(int(size),sha):issues.append(f'{idx}: {label} size/digest differs')
    elif '[output preview truncated]' not in body:
     try:
      wantbody=body.replace('{{WORKDIR}}',d) if 'represents the absolute path of your scratch' in src else body
      if take(kind,data)!=take(kind,wantbody.encode()):
       issues.append(f'{idx}: {label} actual {str(take(kind,data))[:100]!r} vs published {body[:100]!r}')
       # Prove that the *only* difference is a scratch-root substitution or CSV newline presentation.
       reloc=re.sub(r'/tmp/(?:fieldcase-|tmp|task-|job-|fixture-)[A-Za-z0-9_-]+','{{WORKDIR}}',body)
       if reloc!=body and take(kind,data.replace(d.encode(),b'{{WORKDIR}}'))==take(kind,reloc.encode()):
        edits.append([m[0],m[0].replace(body,reloc,1),'scratch'])
       elif kind=='text' and b'\r\n' in data and take(kind,data).replace('\r\n','\n').rstrip('\r\n')==body.rstrip('\r\n'):
        edits.append([m[0],label+' consists of '+str(len(data))+' bytes with SHA-256 `'+hashlib.sha256(data).hexdigest()+'`.\n\nThe actual text uses CRLF line endings. Displayed below with normalized line endings:\n\n```text\n'+body+'\n```','crlf'])
     except Exception as e:issues.append(f'{idx}: {label} format mismatch {str(e)[:100]}')
 return dict(doc=str(doc.relative_to(W)),commands=len(cmds),observables=seen,issues=issues,edits=edits)
if __name__=='__main__':
 ans=[]
 for d in sorted(W.rglob('EXAMPLE.md')):
  try:ans.append(check(d))
  except Exception as e:ans.append(dict(doc=str(d.relative_to(W)),issues=[type(e).__name__+': '+str(e)]))
 print(json.dumps(ans))
