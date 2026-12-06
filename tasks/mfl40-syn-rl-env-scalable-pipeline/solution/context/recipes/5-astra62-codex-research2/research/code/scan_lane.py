from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile,shutil,re,time,random,subprocess,sys,os,traceback,json
from pack import R,dg,write,TOML,TEST
from sample import read
D=R/'scan';D.mkdir(exist_ok=True)
def run(n,st):
 p=R/'cand'/n;nm=n+'-commission';dest=R/'cand'/nm;w=D/n;w.mkdir(exist_ok=True)
 if dest.exists():return
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='scan-') as td:
   t=Path(td);d=t/'task';pub=d/'environment/work';test=d/'tests';sp=test/'spec';cap=t/'capture';cap.mkdir()
   for f,s in [('readback.c',p/'environment/work/readback.c'),('profiles.py',p/'tests/spec/profiles.py'),('scan_book.py',R/'scan_book.py'),('scan_profile.py',R/'scan_profile.py')]:
    for loc in (pub,sp):write(loc/f,s.read_text())
   write(pub/'readback.py',(p/'environment/work/readback.py').read_text())
   for f,s in [('commission.py',R/'scan_solution.py'),('symengine.py',p/'solution/symengine.py'),('equations.py',p/'solution/equations.py')]:
    write(d/'solution'/f,s.read_text());write(pub/f,s.read_text())
   write(d/'solution/solve.sh','#!/bin/bash\nset -euo pipefail\ninstall -m 0644 /solution/{commission.py,equations.py,symengine.py} /work/\n',0o755)
   rng=random.Random(int(st['hash'][:15],16));seeds=[rng.randrange(1<<60) for _ in range(7)]
   write(test/'verify.py',(R/'scan_verify.tpl').read_text().replace('__SEEDS__',repr(seeds)));write(test/'test.sh',TEST,0o755)
   write(d/'environment/Dockerfile',(p/'environment/Dockerfile').read_text());write(d/'task.toml',TOML.replace('__CATEGORY__','data-processing'))
   cmd=['docker','run','--rm','--network','none','--name','scan-'+os.urandom(5).hex(),'--cpus','1.2','--memory','2g','--pids-limit','96','--read-only','--tmpfs','/tmp:rw,exec,size=160m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(pub)+':/work:rw','-v',str(test)+':/tests:ro','-v',str(cap)+':/capture:rw','lab-synth','bash','-c',"""set -eu
cc -O2 -std=c99 -shared -fPIC /work/readback.c -o /work/libreadback.so
python3 -B -c "import sys;sys.path.insert(0,'/tests');import verify;verify.main(capture=True);verify.main(extra=True)"
"""]
   try:q=subprocess.run(cmd,capture_output=True,timeout=104)
   except subprocess.TimeoutExpired:
    subprocess.run(['docker','rm','-f',cmd[cmd.index('--name')+1]],capture_output=True);raise
   if q.returncode:raise ValueError(q.stderr.decode(errors='replace')[-1250:])
   stats=json.loads((cap/'summary.json').read_text());assert stats['distinct']>=5 and stats['slowest']<20
   for f in ['commission.py','equations.py','symengine.py','libreadback.so']:(pub/f).unlink()
   for f in cap.glob('*.sqlite'):shutil.copyfile(f,pub/f.name)
   original=(p/'instruction.md').read_text().split('Implement **')[0];paras=original.split('\n\n')
   useful=[]
   for a in paras:
    if len(a.strip())<90 or len(a)>2200:continue
    if re.search(r'uniqu|planted|sufficien|confirm|guarante|monoton|worker receives|provided.*readings|given.*observations|observations.*match|observed count|/work/|job.json|\b(tests?|solution)\b',a,re.I):continue
    useful.append(a.strip())
   desc='\n\n'.join(useful[:3])
   ticket='# Commission the '+n.replace('-',' ')+' from the integrating scan log\n\n'
   if desc:ticket+=desc+'\n\n'
   ticket+='''The instrument response for one pulse is exactly the integer returned by the public function measurement in **/work/readback.c**. **/work/readback.py** exposes it as reading(settings, probe, config). The logger stores weighted counters rather than a separate reading for every pulse. Commission a bounded integer trim vector for the device and reconstruct the individual pulse values underlying the stored counters.

Implement **/work/commission.py**. The field client runs `python3 /work/commission.py INPUT.sqlite CALIBRATION.sqlite` with absolute filenames from a writable working directory as an ordinary user. Read the existing database and create the new calibration database at the second path; exit 0 within 90 seconds. Python 3.12, sqlite3 in the standard library, a C compiler and z3-solver==5.3.2.0 are installed. Standard output is not compared.

The input DDL and loader are in **/work/scan_book.py**. config_word is the known config vector in slot order; adjustment gives inclusive lower/upper bounds in settings-vector order. Slots within a vector are zero-based. pulse IDs are keys, not array indices. Each pulse's ordered pulse_word entries are its probe vector. A readout has an ordered tap sequence of (pulse ID, gain), a kind, integer bias, positive quantum and an observed integer. For a proposed settings vector the individual readings come from the native function. The exact counter law, including sign, order, hold decay, first edge and floor division, is the public **weighted_counter** in scan_book.py. Every readout must equal its observation. Any boxed integer settings reproducing them all are acceptable; no additional ordering, uniqueness or hidden preferred setting is required.

The output database must provide **trim(slot,value)** with exactly one integer row for each adjustment slot, and **predicted(pulse_id,value)** with exactly one integer row for every pulse ID, containing the individual native response under *those* settings. Row order is immaterial. **check(input_path, output_path, reading)** in scan_book.py implements these acceptance conditions.

Supported field scans are given by **build(path, seed, level, reading)** in **/work/scan_profile.py**, using the public profiles.py and native reading function, nonnegative 63-bit seeds and levels 1–4. The database has a feasible calibration; the seed and generating adjustments are not supplied as input. A small scan and matching commissioning result are **/work/example.sqlite** and **/work/example-calibration.sqlite**. You may use or import the public modules.
'''
   write(d/'instruction.md',ticket);os.rename(d,dest);h=dg(dest);info=read(R/'work'/(n+'.info'))
   write(R/'work'/(nm+'.info'),json.dumps(dict(slug=nm,core=n,fam='scan',idea=info['idea'])))
   write(R/'stats'/(nm+'.json'),json.dumps(dict(hash=h,core=n,fam='scan',**stats)));write(R/'probe'/(nm+'.json'),json.dumps(dict(hash=h,ok=True,n=3,kind='fresh independent native scan acquisitions and record replay')))
   print(time.strftime('%H:%M:%S'),'scan ready',nm,stats,flush=True)
 except Exception as e:write(w/'error',traceback.format_exc()[-1900:]);print('scan error',n,str(e).replace('\n',' ')[-165:],flush=True)
def main():
 seen=set();pend={}
 with ThreadPoolExecutor(7) as ex:
  while not (R/'SCAN_STOP').exists():
   pend={n:f for n,f in pend.items() if not f.done()}
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f)
    if len(pend)>=7:break
    if st.get('fam')!='synth' or n in seen or (R/'cand'/(n+'-commission')).exists():continue
    seen.add(n);pend[n]=ex.submit(run,n,st)
   time.sleep(3)
if __name__=='__main__':main()
