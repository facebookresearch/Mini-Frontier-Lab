cat >repo_observe.py <<'PY'
"""Normalize possible field records and demonstrate actual new-command data flow by tracing file reads."""
import json,os,sys,base64,gzip,shutil,tempfile,subprocess,hashlib,random,copy
from pathlib import Path
sys.path.insert(0,'/cases');from cases import cases
prog=os.environ['APP'];cmds=set(json.loads(os.environ['NEW']));out=Path('/out')
def payload(v):
 if v is None:return b''
 if isinstance(v,(bytes,bytearray)):return bytes(v)
 if isinstance(v,str):return v.encode()
 return json.dumps(v,ensure_ascii=False,allow_nan=False).encode()
def b64(b):return base64.b64encode(b).decode()
def prepare(f):
 fs={}
 for k,v in f.get('files',{}).items():
  z=Path(k);assert z.parts and not z.is_absolute() and '..' not in z.parts;fs[k]=payload(v)
 aa=[]
 for step in f['steps']:
  a=[str(k) for k in step.get('args',[])];x=a[0].rsplit('/',1)[-1] if a else ''
  if x in (prog,prog+'.py','legacy.py'):a=a[1:]
  if a and a[0] in ('python3','python') and len(a)>1 and a[1].rsplit('/',1)[-1] in (prog,prog+'.py','legacy.py'):a=a[2:]
  aa.append((a,payload(step.get('stdin',''))))
 assert 0<len(aa)<=14 and sum(len(v) for v in fs.values())<600000
 return {'name':str(f.get('name','field'))[:90],'files':fs,'steps':aa}
def snap(w):return {p.relative_to(w).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in w.rglob('*') if p.is_file() and not p.is_symlink() and p.stat().st_size<4000000}
def trial(f):
 tags=[];effects=[];written={};flow=0;newops=set()
 with tempfile.TemporaryDirectory() as tmp:
  t=Path(tmp);os.chown(t,65534,65534);w=t/'job';w.mkdir();os.chown(w,65534,65534)
  for k,b in f['files'].items():
   p=w/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
   for z in [p,*p.parents]:
    if z==w:break
    os.chown(z,65534,65534)
  for a,b in f['steps']:
   log=t/'reads';log.unlink(missing_ok=True);old=snap(w)
   r=subprocess.run([sys.executable,'-B','/reader.py',*a],cwd=w,input=b,capture_output=True,timeout=6,user=65534,group=65534,extra_groups=(),env={'APP':prog,'LOG':str(log),'HOME':str(w),'LC_ALL':'C.UTF-8','TZ':'UTC','PYTHONHASHSEED':'0','PYTHONDONTWRITEBYTECODE':'1','PATH':'/usr/local/bin:/usr/bin:/bin'})
   if r.returncode:return None,(a,r.returncode,(r.stderr+r.stdout)[:280].decode(errors='replace'))
   rd=set(json.loads(log.read_text())) if log.exists() else set();aft=snap(w);ch={k:v for k,v in aft.items() if old.get(k)!=v};tag=a[0] if a else ''
   if tag in cmds:
    newops.add(tag);flow+=int(any(k in written and written[k]!=tag for k in rd));written.update({k:tag for k in ch})
   tags.append((tag,sorted(rd),sorted(ch)));effects.append((hashlib.sha256(r.stdout).hexdigest(),ch,sorted(old.keys()-aft.keys())))
  if not newops:return None,('no_new_commands',)
  return (hashlib.sha256(json.dumps(effects,sort_keys=True).encode()).hexdigest(),int(len(newops)>=2 and flow>0),tags),None
def main():
 records=[];bad=[];traces=[];seen=set();pairs=0;random.seed(938471)
 def add(f):
  nonlocal pairs
  try:
   obs,why=trial(f)
   if obs is None:
    if len(bad)<10:bad.append(str(why)[:460])
    return
   key,flow,tags=obs
   if key in seen:return
   seen.add(key);records.append(f);pairs+=flow;traces.append((f,tags))
  except Exception as e:
   if len(bad)<10:bad.append(str(e)[:300])
 it=iter(cases())
 for i in range(55):
  try:f=next(it)
  except StopIteration:break
  except Exception as e:bad.append(str(e)[:250]);break
  try:g=prepare(f);add(g)
  except Exception as e:bad.append(str(e)[:180])
 # Join known successful workflows by wiring one actually produced file into a different command's measured read operand.
 g=random.Random(456117);opts=[]
 if pairs<5:
  for f,ts in traces:
   for h,hs in traces:
    for i,(op,rd,ch) in enumerate(ts):
     if op not in cmds:continue
     for j,(nextop,reads,_) in enumerate(hs):
      if nextop not in cmds or op==nextop:continue
      for dst in ch:
       for src in reads:
        if src not in h['files'] or src not in h['steps'][j][0]:continue
        merged=dict(h['files']);merged.pop(src,None);merged.update(f['files'])
        args,stdin=h['steps'][j];args=[dst if v==src else v for v in args]
        k={'name':'handoff-'+str(i)+'-'+f['name']+'-'+h['name'],'files':merged,'steps':f['steps'][:i+1]+[(args,stdin)]}
        opts.append((2*(dst==src)+1*(Path(dst).suffix==Path(src).suffix)+g.random(),k))
  for _,f in sorted(opts,key=lambda x:-x[0])[:100]:
   add(f)
   if pairs>=6 and len(records)>=12:break
 metrics=dict(success=len(records),dataflow_pairs=pairs,actual_rejections=bad[:10],join_candidates=len(opts));(out/'workflow.json').write_text(json.dumps(metrics))
 assert len(records)>=9 and pairs>=4,metrics
 data=[{'name':f['name'],'files':{k:b64(v) for k,v in f['files'].items()},'steps':[{'args':a,'stdin':b64(b)} for a,b in f['steps']]} for f in records[:50]]
 z=b64(gzip.compress(json.dumps(data).encode(),mtime=0));assert len(z)<1800000
 (out/'cases.py').write_text('import base64,json,gzip\nDATA='+repr(z)+'''\ndef cases():
    for f in json.loads(gzip.decompress(base64.b64decode(DATA))):
        yield {'name':f['name'],'files':{k:base64.b64decode(b) for k,b in f['files'].items()},'steps':[{'args':s['args'],'stdin':base64.b64decode(s['stdin'])} for s in f['steps']]}
''')
if __name__=='__main__':main()
PY
cat >repo_reader.py <<'PY'
import sys,os,json
from pathlib import Path
w=Path.cwd();seen=set();prog='/usr/local/bin/'+os.environ['APP'];source=compile(Path(prog).read_bytes(),prog,'exec');f=open(os.environ['LOG'],'w')
def trace(ev,args):
 if ev=='open' and isinstance(args[0],(str,bytes)) and ((args[1] is not None and ('r' in args[1] or '+' in args[1])) or (args[1] is None and int(args[2])&os.O_ACCMODE!=os.O_WRONLY)):
  name=os.fsdecode(args[0]);p=Path(name)
  try:k=(w/p).relative_to(w).as_posix()
  except ValueError:return
  seen.add(k)
sys.argv[0]=prog;sys.addaudithook(trace)
try:exec(source,{'__name__':'__main__','__file__':prog,'__builtins__':__builtins__})
finally:json.dump(sorted(seen),f);f.close()
PY
cat >repo_recovery.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,random,time,shutil,tempfile,textwrap,ast,re,subprocess,hashlib
from pack import R,write
from sample import read
from repo_author import split
from repo_pack import build
D=R/'repo-recovery';D.mkdir(exist_ok=True)
def native_extension(old,ext):
 base=ast.parse(old);a=ast.parse(ext);actions=[];defs=lambda m:{v.name for v in m.body if isinstance(v,(ast.FunctionDef,ast.ClassDef))}
 collision=defs(base)&defs(a);names={n:'ux_isolated_'+n for n in collision};items=[]
 for node in a.body:
  if isinstance(node,ast.If) and '__name__' in ast.unparse(node.test) and '__main__' in ast.unparse(node.test):actions.append('removed embedded standalone main dispatch');continue
  if isinstance(node,ast.ImportFrom) and node.module=='__future__':continue
  items.append(node)
 a.body=items
 class Fix(ast.NodeTransformer):
  def visit_Name(self,n):
   if n.id in names:n.id=names[n.id]
   return n
  def visit_FunctionDef(self,n):
   if n.name in names:n.name=names[n.name]
   return self.generic_visit(n)
  visit_ClassDef=visit_FunctionDef
 Fix().visit(a);s=ast.unparse(a)
 if names:actions.append('isolated '+str(len(names))+' overlapping function/class names')
 dispatcher=next(n for n in a.body if isinstance(n,ast.FunctionDef) and n.name=='upgrade_main');ds=ast.unparse(dispatcher)
 if re.search(r'(?m)^\s*(?:sub|cmd|command|subcmd|subcommand|action|op)\s*=\s*argv\[1\]',ds) and not re.search(r'(?m)^\s*(?:sub|cmd|command)\s*=\s*argv\[0\]',ds):
  s=s.replace('def upgrade_main(', 'def ux_full_argv(');s+='\n\ndef upgrade_main(argv):\n    import sys\n    return ux_full_argv([sys.argv[0],*argv])\n';actions.append('internal dispatcher expects command at index 1')
 return s+'\n',actions
def fix(w,pf):
 n=w.name;stable=D/n;stable.mkdir(exist_ok=True);tag=hashlib.sha256(pf.read_bytes()).hexdigest()[:14];wd=stable/tag;wd.mkdir(exist_ok=True);src=read(w/'source.json');pu=R/'cand'/n
 try:
  old=(pu/'solution/portable.py').read_text();ext,adjust=native_extension(old,(w/'increment.py').read_text());pre,entry=split(old);commands=read(w/'commands.json');slug=next(p.name for p in (pu/'environment/work/archive').iterdir() if p.name!='released.c.gz')
  combined=pre+'\n'+ext+'\nif __name__=="__main__":\n    import sys\n    if len(sys.argv)>1 and sys.argv[1] in UPGRADE_COMMANDS:\n        raise SystemExit(upgrade_main(sys.argv[1:]))\n    else:\n'+textwrap.indent(entry,'        ')+'\n';compile(combined,n,'exec')
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   t=Path(td);write(t/'cases.py',pf.read_text());write(t/'app.py',combined);cid='upobs-'+os.urandom(5).hex()
   cmd=['docker','run','--rm','--name',cid,'--network','none','--read-only','--cpus','1','--memory','1g','--pids-limit','60','--tmpfs','/tmp:rw,exec,size=120m','-e','PYTHONDONTWRITEBYTECODE=1','-e','NEW='+json.dumps(commands),'-e','APP='+slug,'-v',str(t)+':/cases:ro','-v',str(t/'app.py')+':/usr/local/bin/'+slug+':ro','-v',str(R/'repo_reader.py')+':/reader.py:ro','-v',str(R/'repo_observe.py')+':/observe.py:ro','-v',str(wd)+':/out:rw','python:3.12-slim-bookworm','python3','-B','/observe.py']
   try:r=subprocess.run(cmd,capture_output=True,timeout=135)
   except subprocess.TimeoutExpired:subprocess.run(['docker','rm','-f',cid],capture_output=True);raise
   assert r.returncode==0,r.stderr[-500:]
  for f in ['source.json','commands.json','release.md']:shutil.copyfile(w/f,wd/f)
  write(wd/'increment.py',ext);write(wd/'integration.json',json.dumps(dict(adapters=adjust,source=pf.name)))
  build(wd);nm=n[:-9]+'-release-repair';sf=R/'stats'/(nm+'.json');st=read(sf)
  if st.get('fam')=='repo' and not st.get('confirmed_handoffs'):
   st.update(confirmed_handoffs=read(wd/'workflow.json')['dataflow_pairs'],source_adapter=adjust);write(sf,json.dumps(st));print(time.strftime('%H:%M:%S'),'observed handoffs',nm,st['confirmed_handoffs'],adjust,flush=True)
 except Exception as e:write(wd/'check.error',str(e)[-680:]);print('handoff not established',n,str(e)[-100:],flush=True)
def main():
 pd={};seen=set();rng=random.Random(770)
 with ThreadPoolExecutor(6) as ex:
  while not (R/'REPOREC_STOP').exists():
   pd={k:v for k,v in pd.items() if not v.done()};a=[]
   for er in (R/'repo-drafts').glob('*/pack.error'):
    w=er.parent;n=w.name
    if n in pd or (R/'cand'/(n[:-9]+'-release-repair')).is_dir():continue
    for pf in [w/'cases.py',w/'q-cases.py']:
     if not pf.is_file():continue
     key=(n,hashlib.sha256(pf.read_bytes()).hexdigest()[:14])
     if key in seen or (D/n/key[1]/'check.error').is_file():continue
     a.append((rng.random(),key,w,pf))
   for _,k,w,pf in sorted(a,reverse=True):
    if len(pd)>=6:break
    if w.name in pd:continue
    seen.add(k);pd[w.name]=ex.submit(fix,w,pf)
   time.sleep(5)
if __name__=='__main__':main()
PY
python3 -m py_compile repo_reader.py repo_recovery.py repo_observe.py
python3 -u repo_recovery.py >logs/repo-recovery 2>&1