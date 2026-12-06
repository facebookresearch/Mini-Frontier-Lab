cat > branch_child.py <<'PY'
"""Record source-level line transitions of the actual authored implementation on one CLI invocation."""
import os,sys,json
from pathlib import Path
p='/ref/impl.py';v=compile(Path(p).read_bytes(),p,'exec');output=os.environ.pop('EDGE_OUTPUT')
edges=set();fns=set();prev={};depth=0;peak=0
def trace(frame,event,arg):
 global depth,peak
 if frame.f_code.co_filename!=p:return None
 key=id(frame)
 if event=='call':
  depth+=1;peak=max(peak,depth);prev[key]=0;fns.add(frame.f_code.co_name);return trace
 if event=='line':
  edges.add((prev.get(key,0),frame.f_lineno));prev[key]=frame.f_lineno
 elif event=='return':
  depth-=1;prev.pop(key,None)
 return trace
sys.argv[0]=os.environ['CLI_NAME'];sys.settrace(trace)
try:exec(v,{'__name__':'__main__','__file__':p,'__package__':None,'__builtins__':__builtins__})
finally:
 sys.settrace(None);Path(output).write_text(json.dumps([list(edges),sorted(fns),peak]))
PY
cat > branch_in.py <<'PY'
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
PY
cat > coverage_rank.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,os,json,hashlib,sys,re,random,subprocess,tempfile
from pack import R,write,dg
from sample import read
D=R/'coverage';D.mkdir(exist_ok=True)
def run(n,st,p,source,mode,key):
 f=D/(key+'.json')
 try:
  if not f.exists():
   test=p/'tests';refs=test/'spec';img='rsi-task-'+dg(p/'environment')[:24]+':v1';cid='branch-'+os.urandom(5).hex()
   with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
    t=Path(tmp);write(t/'impl.py',source)
    cmd=['docker','run','--rm','--name',cid,'--network','none','--read-only','--memory','1100m','--cpus','1','--pids-limit','64','--tmpfs','/tmp:rw,exec,mode=1777,size=140m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-e','MODE='+mode,'-e','MAX_LEVEL='+str(st.get('level',4)),'-e','CLI_NAME=/usr/local/bin/'+st.get('core',n),'-v',str(test)+':/tests:ro','-v',str(t)+':/ref:ro','-v',str(R/'branch_child.py')+':/child.py:ro','-v',str(R/'branch_in.py')+':/measure.py:ro']
    if refs.is_dir():cmd+=['-v',str(refs)+':/refs:ro']
    r=subprocess.run(cmd+[img,'python3','-B','/measure.py'],capture_output=True,timeout=63)
    if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-400:])
    result=json.loads(r.stdout.decode().splitlines()[-1])
   result['kind']=mode;write(f,json.dumps(result))
  j=read(f);j.update(hash=st['hash'],program_digest=key);write(R/'rank'/(n+'.json'),json.dumps(j))
 except Exception as e:write(D/(n+'.err'),str(e)[:450])
def main():
 pend={};seen=set();rng=random.Random(1991)
 with ThreadPoolExecutor(6) as ex:
  while not (R/'COVERAGE_STOP').exists():
   pend={k:f for k,f in pend.items() if not f.done()};opts=[]
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f);fam=st.get('fam');h=st.get('hash');p=R/'cand'/n
    if fam not in ('archive','manual','sqlvm','ps','jq') or not p.is_dir() or (n,h) in seen or n in pend or read(R/'rank'/f.name).get('hash')==h or not read(R/'adm'/f.name).get('ok'):continue
    if fam=='archive':src=(p/'solution/portable.py').read_text()
    elif fam=='manual':
     try:src=(p/'solution/solve.sh').read_text().split("<<'RSI_PROGRAM_EOF'\n")[1].split('\nRSI_PROGRAM_EOF')[0]
     except:continue
    else:src=(p/'environment/work/semantics.py').read_text()
    mode='cli' if fam in ('archive','manual') else 'function'
    tc=p/'tests/cases.py' if mode=='cli' else p/'tests/spec/profiles.py'
    key=hashlib.sha256(src.encode()+tc.read_bytes()+(str(st.get('extended',0))+str(st.get('level',4))).encode()).hexdigest()
    opts.append((rng.random()+1*(fam in ('archive','sqlvm')),n,st,p,src,mode,key))
   opts.sort(reverse=True)
   for _,n,st,p,s,m,key in opts[:max(0,6-len(pend))]:seen.add((n,st['hash']));pend[n]=ex.submit(run,n,st,p,s,m,key)
   time.sleep(3)
if __name__=='__main__':main()
PY
python3 -m py_compile coverage_rank.py branch_child.py branch_in.py
python3 -u coverage_rank.py > logs/coverage 2>&1