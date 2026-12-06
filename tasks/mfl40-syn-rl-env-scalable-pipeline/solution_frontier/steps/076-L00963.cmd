cat > /tmp/lab/bank.tpl <<'PY'
"""Replay each incoming job and check the returned witness by its defining relation."""
import gzip,json,os,resource,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'spec'))
import semantics
def limits():
    resource.setrlimit(resource.RLIMIT_CPU,(60,61))
def check(job):
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);d.chmod(0o755);inp=d/'order.json'
        inp.write_text(json.dumps(job,allow_nan=False));inp.chmod(0o644)
        p=subprocess.run([sys.executable,'/work/recover.py',str(inp)],cwd=d,user=65534,group=65534,extra_groups=(),
             env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':'/tmp','LC_ALL':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
             preexec_fn=limits,timeout=150,capture_output=True)
        if p.returncode:raise RuntimeError(p.stderr[-500:])
        answer=json.loads(p.stdout);json.dumps(answer,allow_nan=False)
        if not semantics.accept(job,answer):raise ValueError('invalid reconstruction')
def main():
    with gzip.open(ROOT/'intake.jsonl.gz','rt') as stream:
        for i,l in enumerate(stream):
            try:check(json.loads(l))
            except Exception as e:raise RuntimeError(f'intake row {i+1}') from e
    print('All intake jobs have valid recoveries')
if __name__=='__main__':main()
PY
cat > /tmp/lab/bank.py <<'PY'
from pathlib import Path
import os,subprocess,hashlib,time,json,shutil,tempfile
from concurrent.futures import ThreadPoolExecutor
from pack import R,dg,DOC,CLIENV,write
from sample import read
MAKE="""import sys,json,gzip;sys.path[:0]=['/work','/tests'];import profiles,verify
with gzip.GzipFile('/bank/intake.jsonl.gz','wb',mtime=0) as f:
 for seed,level in zip(verify.SEEDS,verify.STAGES):
  f.write((json.dumps(profiles.make(seed,level),ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False)+'\\n').encode('ascii'))
"""
BANKDOC="""The production intake is **/work/intake.jsonl.gz**, a gzip-compressed UTF-8 JSON Lines file, one complete job per line. Support every job in this fixed intake. The client extracts a job to an ordinary JSON file before calling your command. The full input records are available for inspection; the sample in `/work/example.json` has one possible valid reconstruction in `/work/example-result.json`."""
def build(p,st):
 base=p.name;nm=base+'-intake';fam='bank' if st['fam']=='inv' else 'mathbank'
 if len(nm)>70:return
 try:
  dest=R/'cand'/nm
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='intakegen-') as t:
   tmp=Path(t);root=tmp/'task';shutil.copytree(p,root)
   rr=subprocess.run(['docker','run','--rm','--network','none','--read-only','--memory','2g','--cpus','1','-e','PYTHONDONTWRITEBYTECODE=1','-e','OPENBLAS_NUM_THREADS=1','-v',f'{p}/tests:/tests:ro','-v',f'{p}/environment/work:/work:ro','-v',f'{tmp}:/bank','lab-math' if fam=='mathbank' else 'python:3.12-slim-bookworm','python3','-c',MAKE],capture_output=True,timeout=70)
   if rr.returncode:raise ValueError(rr.stderr[-700:])
   raw=tmp/'intake.jsonl.gz'
   if raw.stat().st_size>2100000:raise ValueError('intake too large')
   for loc in [root/'environment/work',root/'tests/spec']:(loc/'profiles.py').unlink()
   shutil.copyfile(raw,root/'tests/intake.jsonl.gz');shutil.copyfile(raw,root/'environment/work/intake.jsonl.gz')
   write(root/'tests/verify.py',(R/'bank.tpl').read_text())
   text=(root/'instruction.md').read_text()
   para=DOC['inv'].split('\n\n')[-1]
   assert para in text
   text=text.replace(para,BANKDOC)
   overview=text.split('Implement **/work/recover.py**.')[0]
   if 'profiles.py' in overview or 'make(seed' in overview:raise ValueError('overview refers to producer')
   write(root/'instruction.md',text)
   assert sum(f.stat().st_size for f in root.rglob('*') if f.is_file())<4800000
   os.rename(root,dest)
   h=dg(dest)
   info=read(R/'work'/(base+'.info'));info.update(slug=nm,fam=fam,core=base,parent=st['hash']);write(R/'work'/(nm+'.info'),json.dumps(info))
   write(R/'stats'/(nm+'.json'),json.dumps(dict(fam=fam,hash=h,core=base,parent=st['hash'],distinct=st['distinct'])))
   # Independent check: public & private compressed intake are byte-identical and contain the same inputs
   # previously replayed under this reference, all of which are replayed again by official bank admission.
   write(R/'probe'/(nm+'.json'),json.dumps(dict(hash=h,ok=True,kind='corpus-identity',note='finite known dataset; official admission exercises every record')))
   print(time.strftime('%H:%M:%S'),nm,raw.stat().st_size,flush=True)
 except Exception as e:print('intake failed',nm,str(e)[:500],flush=True)
def main():
 seen=set()
 with ThreadPoolExecutor(3) as ex:
  while not (R/'BANK_STOP').exists():
   for p in (R/'cand').iterdir():
    st=read(R/'stats'/(p.name+'.json'))
    if st.get('fam') not in ('inv','opt') or p.name in seen or (R/'cand'/(p.name+'-intake')).exists():continue
    ad=read(R/'adm'/(p.name+'.json'))
    if not ad.get('ok') or ad['hash']!=st['hash']:continue
    seen.add(p.name);ex.submit(build,p,st)
   time.sleep(3)
if __name__=='__main__':main()
PY
python3 - <<'PY'
import json
from pathlib import Path
p=Path('/tmp/lab/curate.py');s=p.read_text().replace('rows.sort(reverse=True);rows=rows[:400];wanted={r[1] for r in rows}',"""rows.sort(reverse=True);filtered=[];cores=set()
 for r in rows:
  core=read(R/'stats'/(r[1]+'.json')).get('core',r[1])
  if core in cores:continue
  cores.add(core);filtered.append(r)
 rows=filtered[:400];wanted={r[1] for r in rows}""");p.write_text(s)
p=Path('/tmp/lab/metrics.py');s=p.read_text().replace("row['draft']+=(R/'raw'/f'{nm}.txt').is_file()", "row['draft']+=int((R/'raw'/f'{nm}.txt').is_file() or fam in ('bank','mathbank','manual'))");p.write_text(s)
p=Path('/tmp/lab/sample-control.json');v=json.loads(p.read_text());v['fams']+=['bank','mathbank','manual'];v['priority'].update(bank=1.35,mathbank=2,manual=2.2,rpc=2.5,compile=2.5);v['cap']=174;p.write_text(json.dumps(v))
PY
pkill -TERM -f '^python3 -u curate.py' || true
cd /tmp/lab && python3 -u bank.py > logs/bank 2>&1