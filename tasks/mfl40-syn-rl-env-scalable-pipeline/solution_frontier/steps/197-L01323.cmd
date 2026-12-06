cat > compat_observe.py <<'PY'
"""Equivalence of the values recorded by the deployment acceptance tool."""
import json,hashlib
def _bad(s):raise ValueError(s)
def normalized(b):
    try:
        t=b.decode('utf-8')
    except UnicodeError:
        return ('bytes',len(b),hashlib.sha256(b).hexdigest())
    def one(s):return json.dumps(json.loads(s,parse_constant=_bad),sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))
    try:return ('json',one(t))
    except (ValueError,RecursionError):pass
    ls=[line for line in t.splitlines() if line.strip()]
    if len(ls)>1:
        try:return ('json-lines',tuple(one(line) for line in ls))
        except (ValueError,RecursionError):pass
    return ('text',t.rstrip('\n'))
PY
cat > portable_start.py <<'PY'
"""Source-only worker runtime used in the deployment appliance."""
import os,sys
name=sys.argv.pop(1)
sys.argv[0]=name
with open(name,'rb') as f:
    code=compile(f.read(),name,'exec')
def policy(event,args):
    if event in {'subprocess.Popen','os.exec','os.posix_spawn','os.system','os.fork','os.forkpty','ctypes.dlopen','ctypes.dlsym'}:
        raise RuntimeError('operation unavailable on the source-only worker: '+event)
sys.addaudithook(policy)
exec(code,{'__name__':'__main__','__file__':name,'__package__':None,'__builtins__':__builtins__})
PY
cat > archive_verify.tpl <<'PY'
"""Compare the offline archived CLI and the delivered source on identical isolated transactions."""
from pathlib import Path
import hashlib,json,random,os,shutil,subprocess,sys,tempfile,copy,time
D=Path(__file__).absolute().parent
sys.path.insert(0,str(D))
from cases import cases
from comparison import normalized
SLUG='__SLUG__'
ROOT=Path('/opt/portable-root')
CMD='/usr/local/bin/'+SLUG
PYTHON='/usr/local/bin/python3.12'
def raw(v):return v.encode() if isinstance(v,str) else bytes(v)
def srcdest(p):
    a=Path(p)
    if a.is_absolute() or '..' in a.parts or not a.parts:raise ValueError('fixture path outside working directory')
    return ROOT/'job'/a
def clear():
    for k in ['job','tmp']:
        p=ROOT/k
        if p.exists():shutil.rmtree(p)
        p.mkdir();os.chown(p,65534,65534);p.chmod(0o1777 if k=='tmp' else 0o755)
def stage(is_vendor):
    impl=ROOT/CMD[1:]
    impl.unlink(missing_ok=True)
    shutil.copyfile((D/'archive.native') if is_vendor else Path('/work/portable.py'),impl)
    impl.chmod(0o755 if is_vendor else 0o644)
    shutil.copyfile(D/'start.py',ROOT/'start.py')
def drop():
    os.chroot(ROOT);os.chdir('/job');os.setgroups([]);os.setgid(65534);os.setuid(65534)
def state():
    v={}
    for p in sorted((ROOT/'job').rglob('*')):
        key=p.relative_to(ROOT/'job').as_posix()
        if p.is_symlink():v[key]=('link',os.readlink(p))
        elif p.is_dir():v[key]=('directory',)
        elif p.is_file():v[key]=normalized(p.read_bytes())
    return v
def run(f,vendor):
    clear()
    for k,b in f.get('files',{}).items():
        p=srcdest(k);p.parent.mkdir(parents=True,exist_ok=True)
        for par in [p.parent,*p.parent.parents]:
            if par==ROOT:break
            os.chown(par,65534,65534)
        p.write_bytes(raw(b));os.chown(p,65534,65534)
    out=[]
    for s in f['steps']:
        argv=([CMD] if vendor else [PYTHON,'-ISB','/start.py',CMD])+s.get('args',[])
        q=subprocess.run(argv,input=raw(s.get('stdin','')),capture_output=True,preexec_fn=drop,timeout=75,env={'PATH':'/usr/local/bin','HOME':'/job','TZ':'UTC','LC_ALL':'C.UTF-8','PYTHONHASHSEED':'0','PYTHONDONTWRITEBYTECODE':'1','TMPDIR':'/tmp'})
        out.append((q.returncode,normalized(q.stdout),state()))
    return out
def variations(fs):
    # Additional local field records. Keep only transactions accepted normally by the real old implementation.
    ans=[];seen=set()
    for f in fs:
        if len(ans)>=10:break
        for key,payload in list(f.get('files',{}).items())[:5]:
            try:
                j=json.loads(raw(payload));assert isinstance(j,(dict,list))
            except Exception:continue
            def tweak(x,path=()):
                if isinstance(x,dict):return {k:tweak(v,path+(k,)) for k,v in reversed(list(x.items()))}
                if isinstance(x,list):
                    z=[tweak(v,path+(str(i),)) for i,v in enumerate(x)]
                    if len(z)>=2 and len(path)<=2:z=z[1:]+z[:1]
                    return z
                if type(x)==int and 0<abs(x)<100 and path:
                    if str(path[-1]).lower() in ('price','amount','offset','priority','weight','score','delta','value','duration','time','level','width','count','height','length','cost','size'):return x+1
                return x
            b=json.dumps(tweak(j),ensure_ascii=True,separators=(',',':'))
            if json.loads(b)==j or b in seen:continue
            seen.add(b);g=copy.deepcopy(f);g['files'][key]=b;ans.append(g);break
    return ans
def main(capture=False):
    src=Path('/work/portable.py')
    if not src.is_file():raise ValueError('missing /work/portable.py')
    compile(src.read_text(encoding='utf8'),str(src),'exec')
    random.seed(938471);fs=list(cases());vs=variations(fs)
    stage(True);jobs=[];expected=[];count=0
    try:
        for i,f in enumerate(fs+vs):
            obs=run(f,True)
            if i<len(fs) or all(o[0]==0 for o in obs):
                jobs.append(f);expected.append(obs);count+=int(i>=len(fs))
        stage(False)
        for i,(f,exp) in enumerate(zip(jobs,expected)):
            got=run(f,False)
            if got!=exp:
                first=next((j for j,(x,y) in enumerate(zip(got,exp)) if x!=y),0)
                raise ValueError('archived behavior differs for transaction '+str(i)+' step '+str(first)+': '+repr(got[first])[:400]+' versus '+repr(exp[first])[:400])
    finally:
        (ROOT/CMD[1:]).unlink(missing_ok=True);clear()
    if capture:print(json.dumps({'cases':len(fs),'new_transactions':count,'distinct':len({hashlib.sha256(repr(x).encode()).digest() for x in expected})}))
    else:print('Source agrees on all archived workflows')
if __name__=='__main__':main()
PY
cat > archive_lane.py <<'PY'
"""Port lost-source, benign data tools from an actual native behavioral reference to a standard-library Python worker."""
from pathlib import Path
import json,os,re,tempfile,subprocess,sys,shutil,time,random,ast,traceback,hashlib
from concurrent.futures import ThreadPoolExecutor
from packet_none import nothing
PY
sed -i '/from packet_none/d' archive_lane.py
cat >> archive_lane.py <<'PY'
from pack import R,TOML,TEST,write,dg
from sample import read
D=R/'archive';D.mkdir(exist_ok=True)
BLOCK=re.compile(r'\b(?:ctypes|subprocess|marshal|socket|multiprocessing|os\.system|os\.popen|os\.fork|os\.exec\w*|exploit|malware|intrusion|ransomware|shellcode|weapon|pathogen|vulnerability|credential theft|anti-debug|cryptanalysis|security scanner)\b',re.I)
def go(p,st):
 core=p.name;n=core+'-portable';w=D/core;w.mkdir(exist_ok=True);dest=R/'cand'/n
 if dest.exists():return
 try:
  sh=(p/'solution/solve.sh').read_text()
  src=sh.split("<<'RSI_PROGRAM_EOF'\n",1)[1].split('\nRSI_PROGRAM_EOF\n',1)[0]
  if BLOCK.search(core+' '+src):raise ValueError('not eligible for independent pure-data portable runtime')
  binary=w/'archive.native';key=hashlib.sha256(src.encode()).hexdigest()
  if not binary.exists() or (w/'source.sha').read_text()!=key:
   write(w/'legacy.py',src+'\n');binary.unlink(missing_ok=True)
   cmd=['docker','run','--rm','--network','none','--cpus','1','--memory','2g','--read-only','--tmpfs','/tmp:rw,exec,size=200m','--pids-limit','64','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(w)+':/source:rw','lab-archive-compiler','bash','-c',
   'set -eu\ncython -3 --embed -X binding=True,infer_types=False,embedsignature=False,emit_code_comments=False /source/legacy.py -o /tmp/legacy.c\ncc -O1 -s $(python3-config --includes) /tmp/legacy.c $(python3-config --embed --ldflags) -o /source/archive.native']
   q=subprocess.run(cmd,capture_output=True,timeout=120)
   if q.returncode:raise ValueError('compile: '+q.stderr.decode(errors='replace')[-1300:])
   write(w/'source.sha',key)
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='portable-') as tmp:
   t=Path(tmp);d=t/'package';pub=d/'environment/work';v=d/'tests';sol=d/'solution';pub.mkdir(parents=True);v.mkdir(parents=True)
   for f in (p/'environment/work').iterdir():
    if f.is_dir():shutil.copytree(f,pub/f.name)
    elif f.name!='portable.py':shutil.copyfile(f,pub/f.name)
   # Update each actual public demo command to run the archived binary on this host.
   for f in pub.rglob('*.md'):
    txt=f.read_text().replace('/usr/local/bin/'+core,'/work/archive/'+core)
    write(f,txt)
   (pub/'archive').mkdir();shutil.copy2(binary,pub/'archive'/core);shutil.copy2(binary,v/'archive.native')
   for destfile,source in [('start.py','portable_start.py'),('comparison.py','compat_observe.py')]:
    write(v/destfile,(R/source).read_text());write(pub/destfile,(R/source).read_text())
   shutil.copyfile(p/'tests/cases.py',v/'cases.py')
   write(v/'verify.py',(R/'archive_verify.tpl').read_text().replace('__SLUG__',core));write(v/'test.sh',TEST,0o755)
   write(pub/'portable.py',src+'\n')
   write(sol/'portable.py',src+'\n');write(sol/'solve.sh','#!/bin/bash\nset -euo pipefail\ninstall -m 0644 /solution/portable.py /work/portable.py\n',0o755)
   name='port-'+os.urandom(5).hex()
   # Root inside the test image is writable and private per container.
   q=subprocess.run(['docker','run','--rm','--name',name,'--network','none','--memory','2g','--cpus','1.25','--pids-limit','96','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(pub)+':/work:ro','-v',str(v)+':/tests:ro','lab-portable','python3','-B','-c',"import sys;sys.path.insert(0,'/tests');import verify;verify.main(capture=True)"],capture_output=True,timeout=200)
   if q.returncode:raise ValueError(q.stderr.decode(errors='replace')[-1200:])
   ss=json.loads(q.stdout);assert ss['distinct']>=4 and ss['cases']>=8
   (pub/'portable.py').unlink()
   docs=sorted(f.relative_to(pub).as_posix() for f in pub.rglob('EXAMPLE.md'))
   num=len(docs);docnames=', '.join('**/work/'+f+'**' for f in docs)
   title=core.replace('-',' ').title()
   # Only retain a concise usage synopsis from command lines that were actually executed in public demos.
   cmdlines=[]
   for f in sorted(pub.rglob('EXAMPLE.md')):
    for l in f.read_text().splitlines():
     if l.startswith('/work/archive/'+core) and l not in cmdlines:cmdlines.append(l)
   usage='\n'.join(cmdlines[:10])
   ticket=f"""# Port the {title} command to the source-only worker

The {title} data utility is available as a native Linux executable at **/work/archive/{core}**. The deployment worker can distribute a single Python source module; the archived native executable is available on your development workstation only. Write its compatible replacement in **/work/portable.py** (UTF-8 Python 3.12 source). Use the Python standard library. The runtime has no third-party packages, vendor executable, subprocesses, native library loading through ctypes, or network. The replacement must compute the operation from the current inputs and must run without any other application file.

The archived executable itself is the normative behavioral specification. You can execute it with any local examples, using the same arguments, standard input and initial files the replacement will receive. Preserve its CLI semantics, including defaults, conflict/order choices, boundary behavior, errors and output naming. The {num} worked transaction documents {docnames} supply actual inputs, invocation commands and observations. The supported workload consists of local, deterministic file and standard-input transactions of the kinds illustrated by this utility, including different valid field contents, record orders, quantities, and combinations of its commands. Preserve the response on invalid inputs when the utility reports an error. Inputs fit in memory, do not depend on network services or the real date/time, and need no special devices.

Typical archived invocations from the shipped examples:

```sh
{usage}
```

On deployment the source is staged as **/usr/local/bin/{core}** and run by the Python interpreter, with argv[0] set to that path and the original arguments in argv[1:]. The process runs as an ordinary user with a writable working directory /job and temporary directory /tmp, LC_ALL=C.UTF-8 and TZ=UTC. Successive invocations in a transaction share their working directory. Separate transactions start with their own input files. Each invocation must exit within 75 seconds. The runtime launcher is documented in **/work/start.py**.

Match the archived exit status, standard output, and the resulting working-directory tree after each invocation (directories and relative names, symbolic link targets, and contents of all ordinary files). Standard error, file modes and timestamps are not compared. **/work/comparison.py** defines content equivalence for both stdout and files: valid JSON documents and streams of JSON lines have insignificant object-key order and formatting, other UTF-8 text ignores trailing LF characters, and binary data is compared byte for byte. No particular internal algorithm is required.
"""
   write(d/'instruction.md',ticket);write(d/'task.toml',TOML.replace('__CATEGORY__','software-engineering'))
   write(d/'environment/Dockerfile',(R/'build-portable/Dockerfile').read_text()+'WORKDIR /work\nCOPY work/ /work/\n')
   files=[f for f in d.rglob('*') if f.is_file()];assert len(files)<180 and sum(f.stat().st_size for f in files)<4650000
   os.rename(d,dest);h=dg(dest);idea=read(R/'work'/(core+'.info')).get('idea',core)
   write(R/'work'/(n+'.info'),json.dumps(dict(fam='archive',slug=n,core=core,idea=idea)))
   write(R/'stats'/(n+'.json'),json.dumps(dict(hash=h,fam='archive',core=core,parent=st['hash'],**ss)))
   write(R/'probe'/(n+'.json'),json.dumps(dict(ok=True,hash=h,n=ss['new_transactions'],kind='real archived executable versus independent portable source on all original workflows and successful input permutations',**ss)))
   (w/'error').unlink(missing_ok=True);print(time.strftime('%H:%M:%S'),'archive ready',n,ss,flush=True)
 except subprocess.TimeoutExpired as e:
  if 'name' in locals():subprocess.run(['docker','rm','-f',name],capture_output=True)
  write(w/'error',str(e)[:1100])
 except Exception as e:write(w/'error',traceback.format_exc()[-2000:]);print('archive error',core,str(e).replace('\n',' ')[-140:],flush=True)
def main():
 seen=set();pending={};rng=random.Random(351)
 with ThreadPoolExecutor(6) as ex:
  while not (R/'ARCHIVE_STOP').exists():
   pending={n:f for n,f in pending.items() if not f.done()};opts=[]
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f);p=R/'cand'/n
    if st.get('fam')!='manual' or n in pending or n in seen or (R/'cand'/(n+'-portable')).exists() or not p.is_dir():continue
    opts.append((rng.random(),n,p,st))
   opts.sort()
   for _,n,p,st in opts[:max(0,6-len(pending))]:seen.add(n);pending[n]=ex.submit(go,p,st)
   time.sleep(3)
if __name__=='__main__':main()
PY
python3 -m py_compile archive_lane.py portable_start.py compat_observe.py
tail -3 logs/build-portable
tail -3 logs/build-archive
python3 -u archive_lane.py > logs/archive 2>&1