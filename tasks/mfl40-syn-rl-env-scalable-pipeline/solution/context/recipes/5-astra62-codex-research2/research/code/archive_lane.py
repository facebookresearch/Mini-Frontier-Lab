"""Port lost-source, benign data tools from an actual native behavioral reference to a standard-library Python worker."""
from pathlib import Path
import json,os,re,tempfile,subprocess,sys,shutil,time,random,ast,traceback,hashlib
from concurrent.futures import ThreadPoolExecutor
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
   group=core[7:] if st.get('source_method')=='split-authored' and core.startswith('legacy-') else core
   write(R/'work'/(n+'.info'),json.dumps(dict(fam='archive',slug=n,core=group,idea=idea)))
   write(R/'stats'/(n+'.json'),json.dumps(dict(hash=h,fam='archive',core=group,parent=st['hash'],source_method=st.get('source_method','full-ticket'),**ss)))
   write(R/'probe'/(n+'.json'),json.dumps(dict(ok=True,hash=h,n=ss['new_transactions'],kind='real archived executable versus independent portable source on all original workflows and successful input permutations',**ss)))
   (w/'error').unlink(missing_ok=True);print(time.strftime('%H:%M:%S'),'archive ready',n,ss,flush=True)
 except subprocess.TimeoutExpired as e:
  if 'name' in locals():subprocess.run(['docker','rm','-f',name],capture_output=True)
  write(w/'error',str(e)[:1100])
 except Exception as e:write(w/'error',traceback.format_exc()[-2000:]);print('archive error',core,str(e).replace('\n',' ')[-140:],flush=True)
def main():
 seen=set();pending={};rng=random.Random(351)
 with ThreadPoolExecutor(8) as ex:
  while not (R/'ARCHIVE_STOP').exists():
   pending={n:f for n,f in pending.items() if not f.done()};opts=[]
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f);p=R/'cand'/n
    if st.get('fam')!='manual' or n in pending or n in seen or (R/'cand'/(n+'-portable')).exists() or not p.is_dir():continue
    opts.append((rng.random(),n,p,st))
   for p in (R/'legacy_parents').glob('*'):
    n=p.name
    if n in pending or n in seen or (R/'cand'/(n+'-portable')).exists() or not p.is_dir():continue
    meth=(R/'legacy_write'/n/'method').read_text().strip()
    opts.append((rng.random()+.05,n,p,{'hash':dg(p),'source_method':meth}))
   opts.sort()
   for _,n,p,st in opts[:max(0,8-len(pending))]:seen.add(n);pending[n]=ex.submit(go,p,st)
   time.sleep(3)
if __name__=='__main__':main()
