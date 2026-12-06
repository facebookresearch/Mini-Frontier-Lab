from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile,random,json,os,time,shutil,subprocess,hashlib,sys
from pack import R,write,dg
from sample import read
D=R/'coupled-study';D.mkdir(exist_ok=True)
def build(n,st):
 p=R/'cand'/n;core=st['core'];nm=core+'-coupled-acquisition';dest=R/'cand'/nm;w=D/n;w.mkdir(exist_ok=True);h=st['hash']
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   t=Path(td);d=t/'ed';shutil.copytree(p,d);pub=d/'environment/work';test=d/'tests';sp=test/'spec';out=t/'out';out.mkdir()
   for z in (pub,sp):shutil.copyfile(R/'coupled_profile.py',z/'scan_profile.py')
   prog=(d/'solution/commission.py').read_text();assert 'def c_equations(' in prog and 'def recover(' in prog
   prog=prog.replace('s=z3.Solver()\n        x=',"s=z3.Solver();s.set(timeout=17500)\n        x=")
   a='vs={k:m.measure(x,q,c) for k,q in p.items()}';assert a in prog;prog=prog.replace(a,"vs={k:z3.Int('p'+str(k)) for k in p}\n        for k,q in p.items():s.add(vs[k]==m.measure(x,q,c))")
   write(d/'solution/commission.py',prog);write(pub/'commission.py',prog)
   rng=random.Random(int(hashlib.sha256((core+'mixed ports').encode()).hexdigest()[:14],16));seeds=[rng.randrange(1<<61) for i in range(7)]
   write(test/'verify.py',(R/'scan_verify.tpl').read_text().replace('__SEEDS__',repr(seeds)))
   cid='mixlog-'+os.urandom(6).hex()
   cmd=['docker','run','--rm','--name',cid,'--network','none','--cpus','1.1','--memory','1700m','--pids-limit','80','--read-only','--tmpfs','/tmp:rw,exec,size=150m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(pub)+':/work:rw','-v',str(test)+':/tests:ro','-v',str(out)+':/capture:rw','-v',str(R/'coupled_check.py')+':/curve.py:ro','lab-cparse','bash','-c','set -eu\ncc -O2 -std=c99 -shared -fPIC /work/readback.c -o /work/libreadback.so\npython3 -B /curve.py > /capture/controls.json\npython3 -B -c "import sys;sys.path.insert(0,\'/tests\');import verify;verify.main(capture=True);verify.main(extra=True)"']
   try:q=subprocess.run(cmd,capture_output=True,timeout=215)
   except subprocess.TimeoutExpired:subprocess.run(['docker','rm','-f',cid],capture_output=True);raise ValueError('mixed reference exceeded construction budget')
   if (out/'controls.json').exists() and (out/'controls.json').stat().st_size:shutil.copyfile(out/'controls.json',w/'observations.json')
   assert q.returncode==0,q.stderr[-500:];ctl=read(out/'controls.json');met=read(out/'summary.json');assert met.get('distinct',0)>=5 and met['slowest']<22
   for f in out.glob('*.sqlite'):shutil.copyfile(f,pub/f.name)
   for fn in ('libreadback.so','commission.py'):(pub/fn).unlink()
   m=ctl['example'];worksheet="The following small forward sweep illustrates this device's released readback. The config for all calls is `"+json.dumps(m['config'])+"`. The four probes, in column order (or all of them if fewer), are:\n\n```json\n"+json.dumps(m['probes'])+"\n```\n\n| Proposed settings | Native readings in that probe order |\n|---|---|\n"+'\n'.join('| `'+json.dumps(x)+'` | `'+json.dumps(v)+'` |' for x,v in zip(m['settings'],m['readings']))
   src=(p/'instruction.md').read_text();i=src.index('The instrument response for one pulse is exactly');tail=src[i:]
   src='# Calibrate the '+core.replace('-',' ')+' from mixed-channel measurements\n\n'+worksheet+'\n\n'+tail
   src+='\nEach recorded channel mixes at least two pulses; at most floor(number of pulses / 3) integral channels have quantum one, and the other channels are quantized. You must find settings consistent with the joint observations, then recompute the individual pulse values. A solution can use the public generator, but the original pulse values and settings are not input fields. The acquisition program is the precise domain definition.\n';write(d/'instruction.md',src)
   assert not dest.exists();os.rename(d,dest)
  nh=dg(dest);meta=dict(fam='coupled',core=core,hash=nh,prior=h,changed_channels=True,c_source_solver=True,peeled=sum(x['peeled'] for x in ctl['records']),pulses=sum(x['pulses'] for x in ctl['records']),trivial_jobs=sum(x['trivial']>0 for x in ctl['records']),**met);write(R/'stats'/(nm+'.json'),json.dumps(meta));write(R/'work'/(nm+'.info'),json.dumps(dict(fam='coupled',core=core,idea=read(R/'work'/(n+'.info')).get('idea',core))))
  write(R/'probe'/(nm+'.json'),json.dumps(dict(hash=nh,ok=True,n=3,kind='joint bounded constraint model vs real native release on main and extra mixed channels; separate seven independent input controls',**{k:meta[k] for k in ('peeled','pulses','trivial_jobs')})));write(w/'certificate.json',json.dumps(meta));print(time.strftime('%H:%M:%S'),'coupled',nm,meta['slowest'],meta['pulses'],flush=True)
 except Exception as e:write(w/('err-'+h),str(e)[-720:]);print('mixed withheld',n,str(e)[-110:],flush=True)
def main():
 seen=set();pd={};rng=random.Random(9783)
 with ThreadPoolExecutor(6) as ex:
  while not (R/'MIXED_STOP').exists():
   pd={n:v for n,v in pd.items() if not v.done()};q=[]
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f);h=st.get('hash')
    if st.get('fam')!='scan' or not st.get('c_source_solver') or n in seen or n in pd or (D/n/'certificate.json').is_file() or (D/n/('err-'+str(h))).exists():continue
    v=(R/'cand'/n/'environment/work/readback.c').stat().st_size
    q.append((rng.random()+.2*(v>5000)+.45*(st.get('slowest',0)<4),n,st))
   for _,n,st in sorted(q,reverse=True)[:max(0,min(6-len(pd),64-len(seen)))]:seen.add(n);pd[n]=ex.submit(build,n,st)
   time.sleep(5)
if __name__=='__main__':main()
