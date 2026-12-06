import os,sys,json,ast,random,time,subprocess,tempfile,collections,hashlib,signal
from pathlib import Path
sys.path.insert(0,'/tests');sys.path.insert(0,'/refs')
class Stop(Exception):pass
def die(*x):raise Stop
signal.signal(signal.SIGALRM,die)
def main():
 mode=os.environ['MODE'];src=Path('/ref/impl.py');tree=ast.parse(src.read_text())
 sites={n.lineno for n in ast.walk(tree) if isinstance(n,(ast.If,ast.While,ast.For,ast.IfExp,ast.Match,ast.Try))}
 paths=[];fs=set();maxdepth=0;started=time.monotonic();count=0
 if mode=='cli':
  from cases import cases
  random.seed(938471)
  for i,case in enumerate(cases()):
   if i>=36 or time.monotonic()-started>44:break
   arcs=set()
   with tempfile.TemporaryDirectory() as td:
    t=Path(td);os.chown(t,65534,65534);work=t/'work';work.mkdir();os.chown(work,65534,65534)
    for name,body in case.get('files',{}).items():
     if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('path')
     p=work/name;p.parent.mkdir(parents=True,exist_ok=True)
     for y in [p.parent,*p.parent.parents]:
      if y==work:break
      os.chown(y,65534,65534)
     p.write_bytes(body.encode() if isinstance(body,str) else bytes(body));os.chown(p,65534,65534)
    for j,step in enumerate(case['steps'][:12]):
     out=t/'trace';out.unlink(missing_ok=True);stdin=step.get('stdin','')
     try:r=subprocess.run([sys.executable,'-B','/child.py',*step.get('args',[])],input=stdin.encode() if isinstance(stdin,str) else bytes(stdin),cwd=work,env={'CLI_NAME':os.environ['CLI_NAME'],'EDGE_OUTPUT':str(out),'PYTHONHASHSEED':'0','PYTHONDONTWRITEBYTECODE':'1','LC_ALL':'C.UTF-8','TZ':'UTC','HOME':str(work),'PATH':'/usr/local/bin:/usr/bin:/bin'},user=65534,group=65534,extra_groups=(),capture_output=True,timeout=7)
     except subprocess.TimeoutExpired:continue
     if out.exists():
      ed,func,dp=json.loads(out.read_text());arcs.update(tuple(z) for z in ed);fs.update(func);maxdepth=max(maxdepth,dp);count+=1
   if arcs:paths.append(arcs)
 else:
  import profiles,importlib.util
  spec=importlib.util.spec_from_file_location('mod',str(src));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  for i in range(22):
   arcs=set();prev={};level=1+i%int(os.environ.get('MAX_LEVEL','4'));g=profiles.make(65221464+i*104729,level);g=json.loads(json.dumps(g));depth=0
   def tr(f,e,a):
    nonlocal maxdepth,depth
    if f.f_code.co_filename!=str(src):return None
    k=id(f)
    if e=='call':depth+=1;maxdepth=max(maxdepth,depth);prev[k]=0;fs.add(f.f_code.co_name);return tr
    if e=='line':arcs.add((prev.get(k,0),f.f_lineno));prev[k]=f.f_lineno
    if e=='return':depth-=1;prev.pop(k,None)
    return tr
   signal.alarm(4);sys.settrace(tr)
   try:mod.compute(g);count+=1
   except Stop:pass
   finally:sys.settrace(None);signal.alarm(0)
   if arcs:paths.append(arcs)
   if time.monotonic()-started>35:break
 if not paths:raise ValueError('no execution coverage')
 edges=set().union(*paths);d=collections.defaultdict(set)
 for a,b in edges:
  if a in sites:d[a].add(b)
 first=set().union(*paths[:4]);rest=set().union(*paths[4:]) if len(paths)>4 else set();edgebranches={(a,b) for a,b in edges if a in sites}
 out=dict(sites=len(sites),reached=len(d),both=sum(len(bs)>=2 for bs in d.values()),edgecount=len(edges),decision_edges=len(edgebranches),functions=len(fs),max_depth=maxdepth,unique_paths=len({frozenset(x) for x in paths}),new_decision_edges_after_four=len((rest-first)&edgebranches),trace_units=len(paths),calls=count)
 print(json.dumps(out))
if __name__=='__main__':main()
