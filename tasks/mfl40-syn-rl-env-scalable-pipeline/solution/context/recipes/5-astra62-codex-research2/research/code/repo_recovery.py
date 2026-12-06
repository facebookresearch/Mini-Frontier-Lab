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
