cat > new_cases.py <<'PY'
"""Extend a controlled subset of compatibility ports with independently authored valid field records; evaluate against both releases."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,os,random,time,sys,tempfile,subprocess,shutil,re,traceback,hashlib
from pack import R,write,dg
from sample import read
from modwrite import code
from revise import rotate
from api import chat
D=R/'additional';D.mkdir(exist_ok=True)
def new(n,p,w):
 src=(p/'solution/portable.py').read_text()
 old=(p/'tests/cases.py').read_text();core=n[:-9] if n.endswith('-portable') else n
 msg="""Design a second independent engineering conformance corpus for this actual benign field tool. The old executable and its source define compatibility. You see the existing corpus to avoid repeating it. Construct 12–20 realistic NEW local transactions: successful *well-formed* files/records revealing dependent decisions not checked by simple examples. Compose several domain operations, choose exactly meaningful ties/boundaries, variant layouts or real state transitions; no unproductive invalid-file fuzzing. Where appropriate include multi-step filesystem handoffs between subcommands. Only normal supported uses; no vulnerability reproduction, security material, pathological resource inputs, unexpected privileges, symlinks outside cwd, external executables or network. Return solely Python 3.12 stdlib code defining cases() -> iterable of dicts {"name":str,"files":{relative_path:UTF8_str_or_bytes},"steps":[{"args":[strings],"stdin":str_or_bytes}...]}. No outputs/check/rc. Everything deterministically generated with explicit random.Random if needed. Keep total budget tiny. At least eight transactions must succeed on actual CLI with different substantive outputs. Think through file invariants and use actual writers in your own module where needed; cannot import the program under test. No accidental binary blobs in JSON fields unless schema calls for them."""
 s,*_=chat([dict(role='system',content=msg),dict(role='user',content='Actual program:\n'+src+'\nExisting inputs (avoid duplicates):\n'+old[:45000])],'d',10800,.5,True,budget=1650)
 sc=code(s,'cases');assert sc and len(sc)>950;write(w/'additional.py',sc)
def attach(n,p,st,w):
 h=st['hash'];t0=time.time()
 if not st.get('archive_docs') or st.get('extended'):return
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='aug-') as td:
   t=Path(td);d=t/'version';shutil.copytree(p,d);test=d/'tests';pub=d/'environment/work'
   # Temporarily capture the new corpus alone: require at least eight different successful operational transactions.
   shutil.copyfile(w/'additional.py',test/'additional.py')
   orig=(test/'cases.py').read_text();write(test/'base_cases.py',orig);basev=(test/'verify.py').read_text()
   write(test/'cases.py','from additional import cases\n');write(pub/'portable.py',(d/'solution/portable.py').read_text())
   cmd=['docker','run','--rm','--network','none','--cpus','1','--memory','1g','--pids-limit','96','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(pub)+':/work:ro','-v',str(test)+':/tests:ro','lab-portable','python3','-B','-c']
   trial="""import sys,json,random,hashlib;sys.path.insert(0,'/tests');import verify
random.seed(938471);fs=list(verify.cases());assert 8<=len(fs)<=60
verify.stage(True)
inds=[];observed=set()
for i,f in enumerate(fs):
    oo=verify.run(f,True)
    if oo and all(x[0]==0 for x in oo):
        # Prefer distinct changes or actual stdout to distinct initial files.
        sig=[(v[1],sorted((k,a) for k,a in v[2].items() if k not in f.get('files',{}) or a!=verify.normalized(verify.raw(f['files'][k])))) for v in oo]
        dig=hashlib.sha256(repr(sig).encode()).digest()
        if dig not in observed:inds.append(i);observed.add(dig)
assert len(inds)>=8,('only',len(inds),'different successful new results')
print(json.dumps(inds))"""
   r=subprocess.run(cmd+[trial],capture_output=True,timeout=150)
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-900:])
   inds=json.loads(r.stdout)
   write(test/'cases.py',"from base_cases import cases as ordinary\nfrom additional import cases as extended\n\ndef cases():\n    yield from ordinary()\n    yield from (f for i,f in enumerate(extended()) if i in "+repr(set(inds))+")\n")
   r=subprocess.run(cmd+["import sys;sys.path.insert(0,'/tests');import verify;verify.main(capture=True)"],capture_output=True,timeout=190)
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-1000:])
   measured=json.loads(r.stdout);(pub/'portable.py').unlink()
   if not (10<=measured['cases']<=160):raise ValueError('volume')
   assert sum(f.stat().st_size for f in d.rglob('*') if f.is_file())<4875000
   # Extra transactions exercise the same release semantics. Expose their general scope, not their answers.
   doc=(d/'instruction.md').read_text()+'\nThe archived command also defines compatibility when supported operations are used together, including multi-step transactions that consume files produced by a previous invocation. The full reference remains available for such checks during development.\n';write(d/'instruction.md',doc)
   if dg(p)!=h or not rotate(p,d,h):return
  nh=dg(p);st.update(hash=nh,extended=len(inds),prior=h,rev='differential-corpus',**measured);write(R/'stats'/(n+'.json'),json.dumps(st));write(R/'probe'/(n+'.json'),json.dumps(dict(hash=nh,ok=True,n=len(inds),kind='new valid independently authored workflows passed native vs portable parity in clean appliance',**measured)))
  print(time.strftime('%H:%M:%S'),'added',n,len(inds),round(time.time()-t0),flush=True)
 except Exception as e:write(w/('error-'+h),str(e));print('new corpus rejected',n,str(e).replace('\n',' ')[-160:],flush=True)
def main():
 seen=set();tried=set();pend={};fut={};rng=random.Random(643)
 with ThreadPoolExecutor(37) as ex,ThreadPoolExecutor(5) as capture:
  while not (R/'MORE_CHECKS_STOP').exists():
   pend={k:f for k,f in pend.items() if not f.done()};fut={k:f for k,f in fut.items() if not f.done()};opts=[]
   for f in (R/'stats').glob('*.json'):
    st=read(f);n=f.stem;p=R/'cand'/n
    if st.get('fam')!='archive' or not p.is_dir() or st.get('extended'):continue
    # Fixed split before outcome, leave a genuine paired control group on its original workflows.
    if int(hashlib.sha256(n.encode()).hexdigest()[:2],16)%3==0:continue
    w=D/n;w.mkdir(exist_ok=True)
    if not (w/'additional.py').is_file() and n not in seen:opts.append((rng.random(),n,p,w))
    elif (w/'additional.py').is_file() and st.get('archive_docs') and (n,st['hash']) not in tried and len(fut)<5 and n not in fut and not (w/('error-'+st['hash'])).exists():
     tried.add((n,st['hash']));fut[n]=capture.submit(attach,n,p,st,w)
   opts.sort()
   for _,n,p,w in opts[:max(0,37-len(pend))]:seen.add(n);pend[n]=ex.submit(new,n,p,w)
   time.sleep(4)
if __name__=='__main__':main()
PY
python3 -m py_compile new_cases.py
python3 -u new_cases.py > logs/new-cases 2>&1