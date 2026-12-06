cat > harvest_demo.py <<'PY'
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
  if len(examples)<4 and len(json.dumps(fn))+len(json.dumps(outputs))<42000:examples.append([fn,outputs])
 if len(examples)<2 or total<8 or success<5 or len(distinct)<4:raise ValueError(f'insufficient explanatory/useful cases: {len(examples)}/{total}/{success}/{len(distinct)}')
 print(json.dumps(dict(examples=examples,cases=total,distinct=len(distinct),successful=success),ensure_ascii=True,allow_nan=False))
if __name__=='__main__':go()
PY
cat > split_legacy.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,os,re,sys,json,traceback,tempfile,shutil,random,subprocess,hashlib,ast
from pack import R,dg,write
from manual_lane import pkg,OLD,OLD2,M
from sections import parse
from modwrite import code
from sample import read
from api import chat
from author import deny
BASE=R/'legacy_parents';G=R/'legacy_write';BASE.mkdir(exist_ok=True);G.mkdir(exist_ok=True)
def spec_program(w,idea):
 from archive_lane import BLOCK
 n=w.name;w.mkdir(exist_ok=True)
 if (w/'program.py').is_file():return
 prompt=(R/'prompts/archive-program').read_text()
 s,reason,u,_=chat([dict(role='system',content=prompt),dict(role='user',content='Command name: '+n+'\nTechnical application: '+idea)],'d',17500,.58,True,budget=2700)
 prog=code(s,'main');assert prog and not BLOCK.search(prog) and len(prog)>3000,'missing complete eligible program'
 ticket=ast.get_docstring(ast.parse(prog));assert ticket and len(ticket)>700,'missing field manual'
 write(w/'program.py',prog);write(w/'ticket.md',ticket);write(w/'idea',idea);write(w/'method','split-authored')
def spec_cases(w):
 prompt=(R/'prompts/archive-cases').read_text()
 text,*_=chat([dict(role='system',content=prompt),dict(role='user',content='Actual command '+w.name+' source:\n'+(w/'program.py').read_text())],'d',11000,.53,True,budget=1800)
 cases=code(text,'cases');assert cases and len(cases)>1100
 write(w/'cases.py',cases)
def salvage(p):
 n=p.stem;w=G/n;w.mkdir(exist_ok=True)
 if (w/'program.py').is_file():return
 s=parse(p.read_text());prog=s.get('PROGRAM','');ca=s.get('SCENARIOS','')
 compile(prog,n,'exec');assert len(prog)>1500 and len(s.get('TICKET',''))>400
 from archive_lane import BLOCK
 assert not BLOCK.search(n+' '+prog)
 write(w/'program.py',prog);write(w/'ticket.md',s['TICKET']);info=read(R/'work'/(n+'.info'));write(w/'idea',info.get('idea',n));write(w/'method','salvaged-manual')
 if ca:
  try:compile(ca,n,'exec');write(w/'cases.py',ca)
  except:pass
def parent(w):
 n=w.name;dest=BASE/n
 if dest.is_dir():return
 prog=(w/'program.py').read_text();ticket=(w/'ticket.md').read_text();ca=(w/'cases.py').read_text()
 with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='legacy-parent-') as td:
  t=Path(td);p=t/'parent';tests=p/'tests';pub=p/'environment/work';pr=t/'prog';pr.mkdir();write(pr/'legacy.py',prog)
  write(tests/'cases.py',ca)
  cmd=['docker','run','--rm','--network','none','--cpus','1','--memory','1g','--read-only','--tmpfs','/tmp:rw,exec,size=128m','--pids-limit','64','-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(pr)+':/program:ro','-v',str(tests)+':/cases:ro','-v',str(R/'harvest_demo.py')+':/show.py:ro','python:3.12-slim-bookworm','python3','-B','/show.py']
  r=subprocess.run(cmd,capture_output=True,timeout=95)
  if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-1400:])
  j=json.loads(r.stdout)
  for i,(fi,outs) in enumerate(j['examples']):
   sub=pub if i==0 else pub/('case-'+str(i))
   pkg.make_example(sub,n,fi,outs)
   if i:
    doc=(sub/'EXAMPLE.md').read_text().replace('/work/example','/work/case-'+str(i)+'/example')
    write(sub/'EXAMPLE.md',doc)
  write(p/'instruction.md',ticket);write(p/'solution/solve.sh',pkg.solve_sh(n,prog),0o755)
  write(p/'capture.json',json.dumps({k:v for k,v in j.items() if k!='examples'}))
  os.rename(p,dest)
  ip=R/'work'/(n+'.info')
  if not ip.is_file():write(ip,json.dumps(dict(fam='archive-draft',slug=n,idea=(w/'idea').read_text(),method=(w/'method').read_text())))
  print(time.strftime('%H:%M:%S'),'legacy source prepared',n,(w/'method').read_text(),flush=True)
def build(w):
 try:parent(w)
 except Exception as e:
  write(w/'error',traceback.format_exc()[-2200:]);print('harvest error',w.name,str(e).replace('\n',' ')[-140:],flush=True)
def new_program(x):
 n,idea=x;w=G/n
 try:spec_program(w,idea)
 except Exception as e:print('split author issue',n,str(e)[:160],flush=True)
def makecases(w):
 try:spec_cases(w)
 except Exception as e:print('case author issue',w.name,str(e)[:140],flush=True)
def getideas():
 a=[]
 for p in (R/'extra').glob('*.json'):
  for f,n,idea in read(p,[]):
   if f in ('jq','releng','compile','rpc','ps','opt') and len(n)<44:a.append((n,idea))
 for p in (R/'ideas').glob('*.json'):
  for f,n,v in read(p,[]):
   if len(n)<45:a.append((n,v))
 rng=random.Random(6683);rng.shuffle(a);return a
def main():
 pc=set();gens=set();seen=set();sal=set();pend={};cp={};gp={};last=0;ideas=[]
 with ThreadPoolExecutor(7) as ex,ThreadPoolExecutor(64) as au,ThreadPoolExecutor(43) as ca:
  while not (R/'SPLIT_STOP').exists():
   pend={n:f for n,f in pend.items() if not f.done()};gp={n:f for n,f in gp.items() if not f.done()};cp={n:f for n,f in cp.items() if not f.done()}
   for p in (M/'raw').glob('*.txt'):
    n=p.stem
    if n in sal or (R/'cand'/n).exists() or (G/n/'program.py').is_file():continue
    sal.add(n)
    try:salvage(p)
    except:pass
   if time.time()-last>60:ideas=getideas();last=time.time()
   for n,i in ideas:
    if len(gp)>=64:break
    n='legacy-'+n
    if n in gens or (G/n/'program.py').is_file() or (R/'cand'/n).exists() or not re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*',n) or deny.search(n+' '+i):continue
    gens.add(n);gp[n]=au.submit(new_program,(n,i))
   for w in G.iterdir():
    n=w.name
    if (R/'cand'/n).is_dir() or (BASE/n).is_dir() or not (w/'program.py').is_file():continue
    if (w/'cases.py').is_file():
     mt=(w/'cases.py').stat().st_mtime_ns
     if len(pend)<7 and (n,mt) not in seen and n not in pend:
      seen.add((n,mt));pend[n]=ex.submit(build,w)
     elif (w/'error').is_file() and (n,'retry') not in pc and n not in pend and n not in cp and len(cp)<43:
      pc.add((n,'retry'));cp[n]=ca.submit(makecases,w)
    elif n not in pc and n not in cp and len(cp)<43:pc.add(n);cp[n]=ca.submit(makecases,w)
   time.sleep(3)
if __name__=='__main__':main()
PY
cat > prompts/archive-program <<'EOF'
Write one complete original production-style Python 3.12 stdlib command-line data utility implementing a substantial technical workflow in the application brief. This is the original workstation implementation of a Linux field utility; it will be compiled natively and serve as an openly available behavioral specification for a later source-porting assignment. The substantive algorithm MUST remain demanding even when the porting engineer has full format documentation and can run the old implementation on any data. Prefer parsing and rewriting real structured artifacts or execution logs, constructing a nontrivial internal model, applying domain-specific ordering/units/overlap/transaction semantics and emitting a usable recovered or compiled artifact. Preserve the brief's difficult mechanism; do not replace it with cosmetic fields, one primitive, trivial random arithmetic or unrelated chores. 180-350 sensible lines are welcome. Use multiple coherent CLI operations only when naturally related (e.g. inspect vs apply vs check). No network, subprocess, loading outside code, dynamic libraries, security topics, weapons or biology. Standard library only. Deterministic for valid inputs, independent of wall clock, filesystem metadata, random state or working directory name. Full behavior with ASCII or UTF-8 paths relative to cwd; stdout or named files, legible stderr on errors. Handle ordinary edge cases and validation consistently. Use a real main() entry point and if __name__ == "__main__": guard. As the module-level triple-quoted docstring, write an accurate professional FIELD MANUAL of at least 400 words describing this EXACT delivered utility: supported commands/arguments, inputs and output filenames/options/layouts/units, significant branch decisions and equivalence conventions. Do not promise any feature the code does not implement. No references to graders, tasks, hidden tests or a future solution. Output ONLY the entire executable Python source, no other sections or commentary.
EOF
cat > prompts/archive-cases <<'EOF'
Given the exact Python implementation of an offline engineering data utility, write a separate module that produces independent local field transactions covering its actual semantics, including nontrivial interactions and boundary cases. Return ONLY Python 3.12 source defining cases(), an iterable of ≥18 realistic independent dictionaries. Each transaction is {"name":"description","files":{"relative/name":bytes_or_str,...},"steps":[{"args":["actual","arguments"],"stdin":bytes_or_str}, ...]}. Consecutive steps share files. DO NOT include expected outputs, rc, check modes or fixture assertions; actual native/pure implementations will be run for comparison. Keep memory/time small (under 200KB per transaction). Use stdlib only for independent construction of inputs, no import of the utility, sys.path tricks, reading files or subprocesses. The first four scenarios should be short, informative worked examples collectively covering principal subcommands and modes, with input and output sizes small enough to show a new maintainer. Rest: realistic variations and ≥6 deterministic seed-generated interaction cases covering real branches, not only invalid files or decorated repetitions. Include multiple valid object layouts, interacting flags/records, negative/missing input only where defined, ties, boundary units and multistep phase transitions as applicable. Construct actual bytes including checksums/lengths if required, not placeholders. At least 12 cases must normally succeed with substantively different observable outputs. Paths always relative to a fresh cwd. Args are individual strings, no shell syntax. No third parties. End with working cases().
EOF
python3 -m py_compile split_legacy.py harvest_demo.py
python3 -u split_legacy.py > logs/split-legacy 2>&1