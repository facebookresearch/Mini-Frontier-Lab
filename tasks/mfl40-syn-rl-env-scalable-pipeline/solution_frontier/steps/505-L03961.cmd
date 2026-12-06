cat >fieldbook_observe.py <<'PY'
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
PY
cat >fieldbook_pack.py <<'PY'
"""Write a field guide from replayed public transactions, exact CLI declarations and searchable native source anchors."""
from pathlib import Path
import re,os,json,sys,subprocess,shutil,tempfile,time,hashlib,gzip,random,ast,shlex
from concurrent.futures import ThreadPoolExecutor
from pack import R,write,dg
from sample import read
from select_rules import qverdict
D=R/'fieldbook';D.mkdir(exist_ok=True)
def guide(p,book):
 pub=p/'environment/work';py=(p/'solution/portable.py').read_text();tree=ast.parse(py);c=gzip.open(pub/'archive/released.c.gz','rt').read().splitlines()
 tool=Path(book['records'][0]['tool']).name;parts=['# '+tool+' release field guide','The following sessions were recorded by executing the archived program. Open /work/fieldbook/records.json for the complete initial files and standard input. Each file is labelled utf8 or base64. Session numbers start at 1. Reproduce any session from a clean temporary directory with:\n\n```sh\npython3 /work/fieldbook/replay.py /work/fieldbook/records.json 1\n```','## Observed transactions']
 for i,x in enumerate(book['records'],1):
  parts.append(f"**Session {i}** ({x['change']}; based on {x['source']}).")
  for s,o in zip(x['calls'],x['observed']):
   cmd=shlex.join([tool,*s['args']]);msg='exit '+str(o['exit'])
   if o['changed']:msg+='; wrote or changed '+', '.join('`'+k+'`' for k in o['changed'])
   if o['removed']:msg+='; removed '+', '.join('`'+k+'`' for k in o['removed'])
   z=o['stdout']
   if z.get('utf8',''):msg+='; stdout begins '+repr(z['utf8'][:100])
   elif z.get('bytes'):msg+='; stdout '+str(z['bytes'])+' bytes'
   parts.append('- `'+cmd+'`: '+msg+'.')
 decl=[]
 for v in ast.walk(tree):
  if isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute) and v.func.attr in ['add_argument','add_parser','add_subparsers','add_mutually_exclusive_group'] and v.args:
   d=ast.unparse(v);decl.append((v.lineno,d))
 if decl:
  parts+=['## Parser declarations','These declarations from the released program identify argument spelling, flags, and parser-specific defaults. A declaration on a subparser applies in that subparser.\n\n```python\n'+'\n'.join(v for _,v in sorted(decl)[:130])+'\n```']
 names={v.name for v in ast.walk(tree) if isinstance(v,(ast.FunctionDef,ast.AsyncFunctionDef)) and len(v.name)>2 and v.name not in ('__init__','__repr__','__str__')}
 pat=re.compile(r'\b(__pyx_pf_\w+)\s*\(');matches={}
 for i,l in enumerate(c,1):
  if not l.lstrip().startswith('static ') or '{' not in l:continue
  m=pat.search(l)
  if not m:continue
  s=m[1]
  for n in sorted(names,key=len,reverse=True):
   if s.endswith(n) and (len(s)==len(n) or s[-len(n)-1] in '0123456789_'):
    matches.setdefault(n,(s,i));break
 if matches:
  tab=['| Operation name | Line in decompressed C | Function symbol |','|---|---:|---|']
  for n,(symbol,ln) in sorted(matches.items(),key=lambda x:x[1][1])[:90]:tab.append(f'| `{n}` | {ln} | `{symbol}` |')
  parts+=['## Navigating the release','These literal procedure names and line numbers refer to definitions in the complete shipped C translation unit. For example, use `gzip -dc /work/archive/released.c.gz | less` if a pager is available, or inspect the indicated lines with sed.\n\n'+'\n'.join(tab)]
 assert len(decl)+len(matches)>=3
 return '\n\n'.join(parts)+'\n',len(matches),len(decl)
def build(n,st):
 p=R/'cand'/n;nm=n.removesuffix('-portable')+'-release-fieldbook';dest=R/'cand'/nm;w=D/n;w.mkdir(exist_ok=True);h=st['hash']
 try:
  pub=p/'environment/work'
  run=subprocess.run(['docker','run','--rm','--read-only','--network','none','--memory','1g','--cpus','1','--pids-limit','85','--tmpfs','/tmp:rw,exec,size=140m','-v',str(pub)+':/work:ro','-v',str(R/'fieldbook_observe.py')+':/record.py:ro','python:3.12-slim-bookworm','python3','-B','/record.py','--collect'],capture_output=True,timeout=80)
  assert run.returncode==0,run.stderr.decode(errors='replace')[-320:];book=json.loads(run.stdout);doc,names,dc=guide(p,book)
  if dg(p)!=h:return
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   d=Path(td)/'ed';shutil.copytree(p,d);pub=d/'environment/work';write(pub/'FIELD_GUIDE.md',doc);write(pub/'fieldbook/records.json',json.dumps(book,ensure_ascii=True,indent=1)+'\n');shutil.copyfile(R/'fieldbook_observe.py',pub/'fieldbook/replay.py')
   # Field book itself only needs the replayer. Strip collection-only methods.
   replayer=(pub/'fieldbook/replay.py').read_text();replayer=replayer[:replayer.index('def extract(doc):')]+replayer[replayer.index('def replay(args):'):replayer.index("if __name__=='__main__':")]+"if __name__=='__main__':replay(sys.argv[1:])\n";write(pub/'fieldbook/replay.py',replayer)
   original=(p/'instruction.md').read_text();k=re.search(r'(?m)^The [^\n]*? data utility is available as a native Linux executable',original);assert k
   ex=book['records'][0];ops=[shlex.join([Path(ex['tool']).name,*s['args']]) for s in ex['calls']];cmd=' then '.join('`'+o+'`' for o in ops)
   intro=original.split('\n\n',1)[0]+'\n\nPort the complete released command to the deployment worker described below. One operational sequence is '+cmd+'. The accompanying **/work/FIELD_GUIDE.md** is a field log, with inputs, outputs and controlled changes for this utility. It includes a navigation index for the release. Its complete generated C translation unit is **/work/archive/released.c.gz** and its native executable can be run locally. Together these expose the processing rules for the full command.\n\n'
   write(d/'instruction.md',intro+original[k.start():])
   # Replay the new public sessions in the same strict native/Python comparator, too.
   test=d/'tests';fresh=[dict(files=x['files'],steps=[dict(args=v['args'],stdin=v['stdin']) for v in x['calls']]) for x in book['records'] if x['change']!='original public example']
   write(test/'field-records.json',json.dumps(fresh));py=(test/'verify.py').read_text();s='fs=list(cases());';assert s in py
   helper="""def field_cases():
    import base64
    def dec(v):return v['utf8'].encode() if 'utf8' in v else base64.b64decode(v['base64'])
    for f in json.loads((D/'field-records.json').read_text()):
        yield {'files':{k:dec(v) for k,v in f['files'].items()},'steps':[{'args':s['args'],'stdin':dec(s['stdin'])} for s in f['steps']]}
"""
   py=py.replace('def main(capture=False):',helper+'\ndef main(capture=False):').replace(s,'fs=list(cases())+list(field_cases());');assert 'def field_cases()' in py;write(test/'verify.py',py)
   probe=subprocess.run(['docker','run','--rm','--network','none','--cpus','1','--memory','1g','--pids-limit','80','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(pub)+':/work:ro','python:3.12-slim-bookworm','python3','-B','/work/fieldbook/replay.py','/work/fieldbook/records.json'],capture_output=True,timeout=85);assert probe.returncode==0,probe.stderr[-200:]
   assert sum(f.stat().st_size for f in d.rglob('*') if f.is_file())<4650000;os.rename(d,dest)
  nh=dg(dest);st2={**st,'fam':'fieldbook','core':st.get('core',n),'hash':nh,'fieldbook':True,'parent_task':n,'prior':h,'changed_records':book['distinct_changes'],'source_anchors':names,'cli_declarations':dc}
  write(R/'stats'/(nm+'.json'),json.dumps(st2));write(R/'work'/(nm+'.info'),json.dumps(dict(fam='fieldbook',core=st2['core'],idea=read(R/'work'/(n+'.info')).get('idea',n))))
  write(R/'probe'/(nm+'.json'),json.dumps(dict(hash=nh,ok=True,n=len(fresh),kind='public-release controlled file changes with different successful outputs, all published transactions replayed as ordinary user')))
  write(w/'ok.json',json.dumps(st2));print(time.strftime('%H:%M:%S'),'grounded fieldbook',n,len(fresh),names,dc,flush=True)
 except Exception as e:write(w/('err-'+h),str(e)[-550:]);print('book withheld',n,str(e)[-140:],flush=True)
def main():
 seen=set();pd={};rng=random.Random(969)
 with ThreadPoolExecutor(7) as ex:
  while not (R/'FIELDBOOK_STOP').exists():
   pd={n:f for n,f in pd.items() if not f.done()};a=[]
   for q in (R/'stats').glob('*.json'):
    n=q.stem;st=read(q);h=st.get('hash')
    if st.get('fam')!='archive' or not st.get('archive_docs') or n in pd or (n,h) in seen or (D/n/'ok.json').exists() or (D/n/('err-'+str(h))).exists() or getneg('demorun',n,h):continue
    baseline=qverdict(n,h)[0];ad=read(R/'adm'/q.name)
    if not ad.get('ok') or ad.get('hash')!=h:continue
    if baseline is not False and int(hashlib.sha256(n.encode()).hexdigest()[:4],16)%4:continue
    a.append((4*(baseline is False)+1.1*bool(st.get('extended'))+rng.random(),n,st))
   for _,n,st in sorted(a,reverse=True)[:max(0,7-len(pd))]:seen.add((n,st['hash']));pd[n]=ex.submit(build,n,st)
   time.sleep(5)
def getneg(dr,n,h):
 x=read(R/dr/(n+'.json'));return x.get('hash')==h and x.get('ok') is False
if __name__=='__main__':main()
PY
python3 -m py_compile fieldbook_pack.py fieldbook_observe.py
python3 -u fieldbook_pack.py >logs/fieldbook 2>&1