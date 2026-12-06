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
