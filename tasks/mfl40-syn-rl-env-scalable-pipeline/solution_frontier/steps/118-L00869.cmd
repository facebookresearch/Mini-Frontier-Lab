cat > /tmp/lab/sqlvm.tpl <<'PY'
"""Check the deployed query against independently evaluated document reports."""
from pathlib import Path
import json,sqlite3,sys,time,os
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'spec'))
import semantics,profiles
SCHEMA=(ROOT/'spec/schema.sql').read_text()
SEEDS=__SEEDS__
MAX_LEVEL=__LEVEL__
def canon(x):return json.dumps(x,allow_nan=False,separators=(',',':'),sort_keys=True,ensure_ascii=True)
def main(capture=False,extra=False):
    query=Path('/work/report.sql').read_text()
    seeds=([941563240159413,1966101486365,5941267921512,55181396942,719234065145317,812651,14179717113] if extra else SEEDS)
    distinct=set();max_cpu=0.;first=True
    for i in range(0,len(seeds)+1,3):
        db=sqlite3.connect(':memory:');db.executescript(SCHEMA);want={};docset=[]
        for t,seed in enumerate(seeds[i:i+3]):
            level=1+(i+t)%MAX_LEVEL
            job=json.loads(canon(profiles.make(seed,level)))
            exp=semantics.compute(json.loads(canon(job)));key=[11,-4,207][t]+i
            db.execute('INSERT INTO source_documents VALUES(?,?)',(key,canon(job)))
            want[key]=canon(exp);distinct.add(canon(exp));docset.append({'batch_id':key,'payload':job})
        db.commit();db.execute('PRAGMA query_only=ON')
        start=time.process_time();db.set_progress_handler(lambda:int(time.process_time()-start > (4.0 if capture else 60.0)),4000)
        got={}
        for row in db.execute(query):
            if len(row)!=2 or type(row[0])!=int or row[0] in got or not isinstance(row[1],(str,bytes)):
                raise ValueError('expected two columns, one integer ID and JSON text per input row')
            got[row[0]]=canon(json.loads(row[1]))
        dt=time.process_time()-start;max_cpu=max(dt,max_cpu)
        if got!=want:raise ValueError(f'report mismatch, example got {str(got)[:340]} vs {str(want)[:340]}')
        if capture and first:
            (Path('/capture')/'example.json').write_text(json.dumps(docset,indent=1)+'\n')
            (Path('/capture')/'example-result.json').write_text(json.dumps([[k,json.loads(v)] for k,v in want.items()],indent=1)+'\n')
        first=False;db.close()
    if capture:(Path('/capture')/'diversity.json').write_text(json.dumps(dict(distinct=len(distinct),max_cpu=max_cpu)))
    print('All document batches matched their specified reports')
if __name__=='__main__':main()
PY
cat > /tmp/lab/sqlvm_lane.py <<'PY'
from pathlib import Path
import ast,sys,time,json,subprocess,shutil,os,random,traceback,tempfile,re,hashlib
from concurrent.futures import ThreadPoolExecutor
from pack import R,dg,write,TEST,TOML,sections
from sample import read
from sqlcompile import translate
STORE=R/'sqlvm';STORE.mkdir(exist_ok=True)
DDL="""CREATE TABLE source_documents (
  batch_id INTEGER PRIMARY KEY,
  payload TEXT NOT NULL CHECK(json_valid(payload))
);
"""
def work(n,src,prof,info):
 nm=n+'-sqlview';dest=R/'cand'/nm;p=STORE/nm;p.mkdir(exist_ok=True)
 if dest.exists():return
 try:
  sql=translate(src)
  if len(sql)>2000000:raise ValueError('query size >2 MB')
  write(p/'report.sql',sql)
  basefamily=info.get('fam','jq')
  seeds=[random.Random(int(hashlib.sha256((nm+str(i)).encode()).hexdigest()[:16],16)).randrange(1<<62) for i in range(15)]
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='sqlexpr-') as td:
   t=Path(td);d=t/'task';pub=d/'environment/work';test=d/'tests';sp=test/'spec';cap=t/'out';cap.mkdir()
   for loc in (pub,sp):write(loc/'semantics.py',src);write(loc/'profiles.py',prof);write(loc/'schema.sql',DDL)
   write(pub/'report.sql',sql)
   prefix='sql-'+os.urandom(5).hex()
   cmd=['docker','run','--rm','--name',prefix,'--cpus','1','--memory','2g','--read-only','--network','none','--tmpfs','/tmp:rw,size=120m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=1','-v',f'{pub}:/work:ro','-v',f'{test}:/tests:ro','-v',f'{cap}:/capture:rw','python:3.12-slim-bookworm','python3','-B','-c',"import sys;sys.path.insert(0,'/tests');import verify;verify.main(capture=True);verify.main(extra=True)"]
   for lev in [2,1]:
    v=(R/'sqlvm.tpl').read_text().replace('__SEEDS__',repr(seeds)).replace('__LEVEL__',str(lev));write(test/'verify.py',v)
    try:r=subprocess.run(cmd,capture_output=True,timeout=40)
    except subprocess.TimeoutExpired:
     subprocess.run(['docker','rm','-f',prefix],capture_output=True,timeout=20)
     if lev==1:raise ValueError('SQL slow on small workloads');continue
     continue
    if not r.returncode:break
    if not ('interrupted' in r.stderr.decode(errors='replace') and lev==2):raise ValueError(r.stderr.decode(errors='replace')[-1400:])
   else:raise ValueError('could not validate query')
   stats=json.loads((cap/'diversity.json').read_text());assert stats['distinct']>=4,'too few different outputs'
   (pub/'report.sql').unlink()
   for f in cap.glob('example*.json'):shutil.copyfile(f,pub/f.name)
   srcinfo=ast.get_docstring(ast.parse(src)) or ''
   if not srcinfo or len(srcinfo)>3300 or re.search(r'\b(jq|PostScript|Ghostscript)\b|/work/|profiles.py',srcinfo,re.I):
    srcinfo=ast.get_docstring(next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=='compute')) or ''
   if len(srcinfo)>2400 or re.search(r'\b(jq|PostScript|Ghostscript)\b|/work/|profiles.py',srcinfo,re.I):srcinfo=''
   intro='# '+n.replace('-',' ').title()+' report for the embedded database\n\n'
   if srcinfo:intro+=srcinfo.strip()+'\n\n'
   intro+='''The offline inspection client stores job documents in SQLite and needs this computation in its reporting layer. Its schema is /work/schema.sql. Each row of source_documents is an independent job: batch_id is its integer key and payload is JSON text. The field definitions and exact report are given by the public function **compute(job) in /work/semantics.py**. Evaluate the same computation for each decoded payload.

Write **/work/report.sql**, one parameter-free read-only SQLite 3.40.1 query. The client executes it directly on the populated database (query_only enabled, built-in SQLite functions including JSON1, no registered Python functions, extensions or other tables). Return two columns in this order: the unchanged integer batch_id and **JSON text** encoding that row's computed report. Produce exactly one row per input row, in any order, including no rows for an empty table. Column labels and JSON whitespace/key order are immaterial. Array order and scalar types matter.

'''+f'The supported batches contain zero through three documents. Each payload is the JSON representation of a job in the published workload profile, make(seed, level) in /work/profiles.py, for nonnegative 63-bit seeds and levels 1 through {lev}; only the table is available to SQL. Each batch query has 60 CPU seconds. /work/example.json lists a batch with payloads shown as decoded values; /work/example-result.json shows pairs of ID and decoded report. Serialize the report as JSON text in the SQL result.\n'
   write(d/'instruction.md',intro)
   write(d/'environment/Dockerfile','FROM python:3.12-slim-bookworm\nWORKDIR /work\nCOPY work/ /work/\n')
   write(d/'task.toml',TOML.replace('__CATEGORY__','data-processing'));write(test/'test.sh',TEST,0o755)
   write(d/'solution/lower.py',(R/'sqlcompile.py').read_text()+"\nif __name__=='__main__':\n from pathlib import Path\n print(translate(Path('/work/semantics.py').read_text()))\n")
   write(d/'solution/solve.sh','#!/bin/bash\nset -euo pipefail\npython3 /solution/lower.py > /work/report.sql\nchmod 0644 /work/report.sql\n',0o755)
   os.rename(d,dest);h=dg(dest)
   write(R/'work'/(nm+'.info'),json.dumps(dict(fam='sqlvm',slug=nm,idea=info.get('idea',n),core=n)))
   write(R/'stats'/(nm+'.json'),json.dumps(dict(hash=h,fam='sqlvm',core=n,**stats,level=lev)))
   write(R/'probe'/(nm+'.json'),json.dumps(dict(hash=h,ok=True,kind='seven-extra-seeds-sql-vs-python',n=7)))
   print(time.strftime('%H:%M:%S'),'sqlvm',nm,lev,stats,flush=True)
 except Exception as e:write(p/'error',traceback.format_exc()[-2000:]);print('sqlvm reject',nm,str(e).replace('\n',' ')[-160:],flush=True)
def main():
 seen=set();pend={};rng=random.Random(471)
 with ThreadPoolExecutor(7) as ex:
  while not (R/'SQLVM_STOP').exists():
   pend={k:v for k,v in pend.items() if not v.done()};opts=[]
   for p in (R/'modules').iterdir():
    if not (p/'semantics.py').exists() or not (p/'profiles.py').exists():continue
    n=p.name;key=n,(p/'semantics.py').stat().st_mtime_ns,(p/'profiles.py').stat().st_mtime_ns
    if key in seen or n in pend or (R/'cand'/(n+'-sqlview')).exists():continue
    opts.append((rng.random(),p,key))
   opts.sort(reverse=True)
   for _,p,key in opts[:max(0,7-len(pend))]:
    seen.add(key);pend[p.name]=ex.submit(work,p.name,(p/'semantics.py').read_text(),(p/'profiles.py').read_text(),read(R/'work'/(p.name+'.info')))
   time.sleep(2)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u sqlvm_lane.py > logs/sqlvm 2>&1