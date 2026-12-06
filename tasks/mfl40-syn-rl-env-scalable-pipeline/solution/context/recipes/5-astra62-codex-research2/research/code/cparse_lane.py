"""Derive the reference from the same public C unit visible to the agent; data, task and acceptance stay native."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re,os,sys,random,time,shutil,tempfile,subprocess,json,hashlib,traceback
from pack import R,write,dg
from sample import read
from revise import rotate
D=R/'from-c';D.mkdir(exist_ok=True)
def composite(p,st,ent):
 eng=(R/'symengine.py').read_text()
 driver=(p/'solution'/ent).read_text()
 driver=re.sub(r'(?m)^from symengine import [^\n]+\n','',driver).replace("Path(__file__).with_name('equations.py').read_text()","c_equations('/work/readback.c')")
 assert 'equations.py' not in driver and 'symengine' not in driver
 return eng+'\n'+(R/'c_reading.py').read_text()+'\n'+driver
def fix(n,st):
 h=st['hash'];p=R/'cand'/n;w=D/n;w.mkdir(exist_ok=True);fam=st['fam'];ent='commission.py' if fam=='scan' else 'recover.py'
 try:
  text=composite(p,st,ent)
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='from-c-') as tmp:
   t=Path(tmp);d=t/'task';shutil.copytree(p,d);pub=d/'environment/work';test=d/'tests';sp=d/'solution';out=t/'out';out.mkdir()
   for f in sp.glob('*.py'):f.unlink()
   write(sp/ent,text);write(pub/ent,text)
   write(sp/'solve.sh','#!/bin/bash\nset -euo pipefail\ninstall -m 0644 /solution/'+ent+' /work/'+ent+'\n',0o755)
   docker=(d/'environment/Dockerfile').read_text();line='RUN pip install --no-cache-dir pycparser==3.12\n';docker=docker.replace('WORKDIR /work\n',line+'WORKDIR /work\n',1);write(d/'environment/Dockerfile',docker)
   cmd=['docker','run','--rm','--network','none','--read-only','--cpus','1.2','--memory','1800m','--pids-limit','96','--tmpfs','/tmp:rw,exec,size=150m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-e','ENTRY='+ent,'-v',str(pub)+':/work:rw','-v',str(test)+':/tests:ro','-v',str(out)+':/capture:rw','-v',str(R/'cparse_check.py')+':/cmp.py:ro','lab-cparse','bash','-c',"""set -eu
cc -O2 -std=c99 -fPIC -shared /work/readback.c -o /work/libreadback.so
python3 -B /cmp.py > /capture/evidence.json
python3 -B -c "import sys;sys.path.insert(0,'/tests');import verify;verify.main();verify.main(extra=True)"
"""]
   r=subprocess.run(cmd,capture_output=True,timeout=155)
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-1400:])
   j=read(out/'evidence.json');assert j['differential_native_values']>=32
   (pub/ent).unlink();(pub/'libreadback.so').unlink()
   s=(d/'instruction.md').read_text();s+='\nPython includes pycparser==3.12 for reading the supplied C source. You may create your own readable helper modules under /work, or put your entire implementation in the requested entry point. Every device equation used to evaluate the records is present in /work/readback.c.\n';write(d/'instruction.md',s)
   if dg(p)!=h or not rotate(p,d,h):return
  nh=dg(p);st.update(hash=nh,prior=h,c_source_solver=True,**j);write(R/'stats'/(n+'.json'),json.dumps(st));v=read(R/'probe'/(n+'.json'));v.update(hash=nh,ok=True,kind='public C parsed by reference; native differential tests at bound endpoints and new profiles, full old and extra cases replay',**j);write(R/'probe'/(n+'.json'),json.dumps(v))
  write(w/'evidence.json',json.dumps(dict(prior=h,hash=nh,**j)));print(time.strftime('%H:%M:%S'),'C-derived',n,j,flush=True)
 except Exception as e:write(w/('err-'+h),traceback.format_exc()[-1600:]);print('C derivation reject',n,str(e).replace('\n',' ')[-180:],flush=True)
def main():
 seen=set();pending={};rng=random.Random(602)
 with ThreadPoolExecutor(7) as ex:
  while not (R/'CPARSE_STOP').exists():
   pending={k:f for k,f in pending.items() if not f.done()};opt=[]
   for f in (R/'stats').glob('*.json'):
    st=read(f);fam=st.get('fam');n=f.stem;h=st.get('hash')
    if fam not in ('scan','synth') or st.get('c_source_solver') or n in pending or (n,h) in seen or not (R/'cand'/n).is_dir():continue
    if fam=='synth' and not (R/'cand'/(n+'-commission')).is_dir():continue
    # Randomized control split, overridden only after a concrete adverse review of that prior version.
    isneg=read(R/'audit2'/f.name).get('ok')==False or read(R/'qa'/f.name).get('ok')==False
    if not isneg and int(hashlib.sha256(n.encode()).hexdigest()[:4],16)%3==0:continue
    opt.append((2*isneg+1.2*(fam=='scan')+rng.random(),n,st))
   for _,n,st in sorted(opt,reverse=True)[:max(0,7-len(pending))]:seen.add((n,st['hash']));pending[n]=ex.submit(fix,n,st)
   time.sleep(3)
if __name__=='__main__':main()
