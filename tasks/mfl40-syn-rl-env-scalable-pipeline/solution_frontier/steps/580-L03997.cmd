cat >prompts/field-profile <<'EOF'
Write a short deterministic Python 3.12 module defining make(seed, level) for an original, benign command-line data program. Read the actual application's source. Each call must construct ONE meaningful local field job: {"name":str,"files":{relative_path: str_or_bytes},"steps":[{"args":[subcommand and remaining arguments ONLY, all strings],"stdin":optional str_or_bytes}, ...]}. Do not put the program name in args. A generator is not an implementation: use only Python stdlib to create input bytes or legal text records in memory; no file/process/network operations, no expected answers, no imports from the application. For binary inputs derive a correct tiny encoder for exactly the subset used. Include required version headers, lengths, units, valid constraints, interdependent keys and checksums. Aim for a legal workflow on every call. Use random.Random(seed) and four meaningful, different application modes as level varies 1..4 to traverse different code paths. Mix success paths and valid boundary behavior, favor interacting operations in a single working directory where supported. Each case must create non-empty stdout or actual changed output files. Individual payloads below 25 KB, at most 7 CLI calls, short normal runtimes. Return just the complete, executable Python code for make. Prefer one robust parameterized family over 20 hand-copied cases. Do not include a main guard.
EOF
cat >field_profiles.py <<'PY'
"""Independent factorial field input author with success, output diversity and measured branch-trace qualification."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile,os,sys,subprocess,json,time,random,shutil,hashlib,traceback
from pack import R,write,dg
from sample import read
from routed_q import request
from modwrite import code
from author import deny
D=R/'field-profiles';D.mkdir(exist_ok=True)
def produce(w,retry):
 n=w.name;q=D/n;q.mkdir(exist_ok=True);src=(w/'program.py').read_text()
 try:
  msg='Released command: '+n+'\nComplete module:\n'+src
  if retry:msg+='\nEarlier input factory:\n'+(q/'profiles.py').read_text()[:12500]+'\nActual construction/branch result:\n'+(q/'check.error').read_text()[-1250:]
  elif (w/'error').exists():msg+='\nEarlier attempts at independent field data hit this actual issue:\n'+(w/'error').read_text()[-800:]
  s,end,*_=request([dict(role='system',content=(R/'prompts/field-profile').read_text()),dict(role='user',content=msg)],5200,.41,False,.76)
  mod=code(s,'make');assert len(mod)>450 and end=='stop';write(q/('profiles-retry.py' if retry else 'profiles.py'),mod);print(time.strftime('%H:%M:%S'),'field profile written',n,'retry',retry,flush=True)
 except Exception as e:write(q/('retry-author.error' if retry else 'author.error'),repr(e))
def test(w,pf):
 n=w.name;q=D/n;out=q/'measure';out.mkdir(exist_ok=True)
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   t=Path(td);t.chmod(0o755);spec=t/'spec';spec.mkdir();sc=pf.read_text()+"\n\ndef cases():\n    for i in range(36):\n        yield make(9348271+45259*i,1+i%4)\n"
   write(spec/'cases.py',sc);write(t/'impl.py',(w/'program.py').read_text())
   def go(mount,env,cmd,limit):
    base=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','950m','--pids-limit','65','--tmpfs','/tmp:rw,exec,size=140m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0']; cid='fieldtrace-'+os.urandom(5).hex();base+=['--name',cid]
    for k,v in env.items():base+=['-e',k+'='+v]
    for a,b,m in mount:base+=['-v',str(a)+':'+b+':'+m]
    try:r=subprocess.run(base+['python:3.12-slim-bookworm','python3','-B',cmd],capture_output=True,timeout=limit)
    except subprocess.TimeoutExpired:subprocess.run(['docker','rm','-f',cid],capture_output=True);raise
    assert r.returncode==0,r.stderr.decode(errors='replace')[-720:];return r.stdout
   go([(spec,'/cases','ro'),(out,'/out','rw'),(R/'record_fields.py','/record.py','ro'),(t/'impl.py','/usr/local/bin/'+n,'ro')],{'FIELD_TOOL':n},'/record.py',115)
   data=read(out/'metric.json');assert data['unique_success']>=10
   x=go([(t,'/ref','ro'),(out,'/tests','ro'),(R/'branch_child.py','/child.py','ro'),(R/'branch_in.py','/measure.py','ro')],{'CLI_NAME':'/usr/local/bin/'+n,'MODE':'cli'},'/measure.py',62)
   b=json.loads(x);write(q/'arcs.json',json.dumps(b));assert b['unique_paths']>=3 and b['both']>=5 and b['new_decision_edges_after_four']>=1,('coverage lacks varied paths',b)
   cert=dict(app=n,source_hash=hashlib.sha256((w/'program.py').read_bytes()).hexdigest(),**data,**b);write(q/'qualified.json',json.dumps(cert))
   if (R/'legacy_parents'/n).is_dir() or (R/'cand'/n).is_dir():return
   if (w/'cases.py').is_file():shutil.copyfile(w/'cases.py',q/'older-inputs.py')
   write(w/'cases.py',(out/'cases.py').read_text());write(w/'field_profile_method','branch-validated seeded field factory')
   print(time.strftime('%H:%M:%S'),'profile qualified',n,data['unique_success'],b['both'],b['unique_paths'],flush=True)
 except Exception as e:write(q/('check-retry.error' if pf.name=='profiles-retry.py' else 'check.error'),str(e)[-950:]);print('field profile withheld',n,str(e)[-100:],flush=True)
def main():
 done=set();attempt=set();a={};b={};rng=random.Random(12213)
 with ThreadPoolExecutor(13) as ax,ThreadPoolExecutor(5) as bx:
  while not (R/'FIELDFAC_STOP').exists():
   a={k:v for k,v in a.items() if not v.done()};b={k:v for k,v in b.items() if not v.done()};req=[];tests=[]
   for z in (R/'legacy_write').glob('*/program.py'):
    w=z.parent;n=w.name;q=D/n
    if deny.search(n) or (R/'legacy_parents'/n).is_dir() or (R/'cand'/n).is_dir() or (q/'qualified.json').exists() or n in b or n in a:continue
    pf=q/'profiles.py';rt=q/'profiles-retry.py'
    if pf.exists():
     f=rt if rt.exists() else pf
     if (n,f.name) not in attempt and not (q/('check-retry.error' if f==rt else 'check.error')).exists():tests.append((rng.random(),w,f))
     elif (q/'check.error').exists() and not rt.exists() and (n,True) not in done:req.append((rng.random(),w,True))
    elif (n,False) not in done:
     haserr=(w/'error').exists();score=rng.random()+1.1*haserr+.5*(not (w/'cases.py').exists())+.5*((w/'method').read_text().strip()=='split-authored')+min(1,z.stat().st_size/24000)
     req.append((score,w,False))
   for _,w,retry in sorted(req,reverse=True)[:max(0,13-len(a))]:done.add((w.name,retry));a[w.name]=ax.submit(produce,w,retry)
   for _,w,f in sorted(tests,reverse=True)[:max(0,5-len(b))]:attempt.add((w.name,f.name));b[w.name]=bx.submit(test,w,f)
   time.sleep(5)
if __name__=='__main__':main()
PY
python3 -m py_compile field_profiles.py
python3 -u field_profiles.py >logs/field-profiles 2>&1