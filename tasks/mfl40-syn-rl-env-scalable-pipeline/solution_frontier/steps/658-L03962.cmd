cat > lineage_in.py <<'PY'
"""Execute matched archived and delivered commands on verbatim worked examples and additional admissible records."""
from pathlib import Path
import sys,json,os,hashlib,shutil,re,base64,random
sys.path.insert(0,'/tests');sys.path.insert(0,'/measurement');import verify
from fieldbook_observe import extract,raw
Q=Path('/work'); jobs=[]
def fixture(r):return dict(files={k:raw(v) for k,v in r['files'].items()},steps=[dict(args=v['args'],stdin=raw(v['stdin'])) for v in r['calls']])
for f in sorted(Q.rglob('EXAMPLE.md')):jobs.append((str(f.relative_to(Q)),fixture(extract(f))))
if (Q/'fieldbook/records.json').is_file():
 for i,r in enumerate(json.loads((Q/'fieldbook/records.json').read_text())['records'],1):jobs.append(('public fieldbook '+str(i),fixture(r)))
random.seed(938471)
for i,f in enumerate(verify.cases()):
 if i>=45:break
 jobs.append(('verifier '+str(i)+' '+str(f.get('name',''))[:80],f))
verify.stage(True);olds=[verify.run(f,True) for l,f in jobs]
impl=verify.ROOT/verify.CMD[1:];impl.unlink(missing_ok=True);shutil.copyfile('/solution/portable.py',impl);impl.chmod(0o644)
rows=[]
for (label,f),old in zip(jobs,olds):
 new=verify.run(f,False);steps=[]
 for inp,nn,oo in zip(f['steps'],new,old):
  unchanged={k:verify.normalized(verify.raw(v)) for k,v in f.get('files',{}).items()}; files={k:str(v)[:420] for k,v in oo[2].items() if unchanged.get(k)!=v}
  steps.append(dict(args=inp.get('args',[]),exit=oo[0],stdout=str(oo[1])[:640],result_files=files,same_ordinary_state=nn==oo))
 rows.append(dict(label=label,parity=new==old,steps=steps))
print(json.dumps(dict(records=len(rows),matching=sum(x['parity'] for x in rows),differing=[x['label'] for x in rows if not x['parity']],rows=rows)))
PY
cat > lineage.py <<'PY'
"""Independent release provenance and side-by-side replay of any alleged native/portable disagreement."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,time,tempfile,shutil,os,subprocess,json,hashlib,random,gzip
from pack import R,dg,write
from sample import read
from select_rules import qverdict,geth
D=R/'lineage';D.mkdir(exist_ok=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def check(n,st):
 h=st['hash'];p=R/'cand'/n;w=D/n;w.mkdir(exist_ok=True);result=w/(h+'.json');proc=[]
 try:
  so=p/'solution/portable.py';binary=next(x for x in (p/'environment/work/archive').iterdir() if x.name!='released.c.gz');src=so.read_bytes();c=p/'environment/work/archive/released.c.gz';key=digest(src);cache=D/'compiles'/(key+'.json')
  if not cache.is_file():
   with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
    t=Path(td);(t/'legacy.py').write_bytes(src);r=subprocess.run(['docker','run','--rm','--read-only','--network','none','--memory','1200m','--cpus','1','--pids-limit','60','--tmpfs','/tmp:rw,exec,size=180m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(t)+':/source:rw','lab-archive-compiler','bash','-c', '''set -eu
cython -3 --embed -X binding=True,infer_types=False,embedsignature=False,emit_code_comments=False /source/legacy.py -o /tmp/legacy.c
cc -O1 -s $(python3-config --includes) /tmp/legacy.c $(python3-config --embed --ldflags) -o /tmp/reproduced
sha256sum /tmp/legacy.c /tmp/reproduced'''],capture_output=True,timeout=90);assert r.returncode==0,r.stderr[-260:];vals=[l.split()[0] for l in r.stdout.decode().splitlines()];assert len(vals)==2;write(cache,json.dumps(dict(c=vals[0],binary=vals[1],source=key)))
  j=read(cache);d=dict(recompiled_binary_is_public=digest(binary.read_bytes())==j['binary'],public_binary_is_verifier=binary.read_bytes()==(p/'tests/archive.native').read_bytes(),regenerated_c_is_public=c.is_file() and digest(gzip.decompress(c.read_bytes()))==j['c'],rebuilt=j)
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   t=Path(td);shutil.copyfile(R/'lineage_in.py',t/'run.py');shutil.copyfile(R/'fieldbook_observe.py',t/'fieldbook_observe.py');r=subprocess.run(['docker','run','--rm','--network','none','--memory','1300m','--cpus','1','--pids-limit','90','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-v',str(p/'environment/work')+':/work:ro','-v',str(p/'tests')+':/tests:ro','-v',str(p/'solution')+':/solution:ro','-v',str(t)+':/measurement:ro','lab-portable','python3','-B','/measurement/run.py'],capture_output=True,timeout=170);assert r.returncode==0,r.stderr.decode(errors='replace')[-370:];rows=json.loads(r.stdout)
  if dg(p)!=h:return
  write(result,json.dumps(dict(hash=h,task=n,**d,**rows)));print(time.strftime('%H:%M:%S'),'matched release',n,rows['matching'],rows['records'],d['regenerated_c_is_public'],d['recompiled_binary_is_public'],flush=True)
 except Exception as e:write(w/(h+'.error'),str(e)[-450:]);print('lineage unavailable',n,str(e)[:140],flush=True)
def main():
 seen=set();pd={};rng=random.Random(8223)
 with ThreadPoolExecutor(9) as ex:
  while not (R/'LINEAGE_STOP').exists():
   pd={n:v for n,v in pd.items() if not v.done()};a=[]
   for sf in (R/'stats').glob('*.json'):
    n=sf.stem;st=read(sf);h=st.get('hash');f=st.get('fam');w=D/n
    if not h or f not in ('fieldbook','repo','archive') or f=='archive' and not st.get('archive_docs') or n in pd or (n,h) in seen or (w/(h+'.json')).is_file():continue
    if not geth('adm',n,h).get('ok'):continue
    qual=qverdict(n,h)[0];isout=(Path('/app/output/tasks')/n).is_dir();flag=qual is False
    if not flag and not isout and f!='repo':continue
    a.append((6*flag+3*(f=='repo')+2.7*(f=='fieldbook')+1.7*isout+1*(qual is None)+rng.random(),n,st))
   for _,n,st in sorted(a,reverse=True)[:max(0,9-len(pd))]:seen.add((n,st['hash']));pd[n]=ex.submit(check,n,st)
   time.sleep(4)
if __name__=='__main__':main()
PY
python3 -u lineage.py > logs/lineage 2>&1