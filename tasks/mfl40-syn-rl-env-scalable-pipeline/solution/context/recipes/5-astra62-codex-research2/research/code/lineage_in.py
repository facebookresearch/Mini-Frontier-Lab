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
