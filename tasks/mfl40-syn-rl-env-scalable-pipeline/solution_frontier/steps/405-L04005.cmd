cat > /tmp/lab/sql_recover.py <<'PY'
"""Independently authored SQLite queries and measured one-document jobs for larger release reports."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,subprocess,random,os,json,shutil,re,sys,tempfile,hashlib,traceback,ast
from pack import R,write,dg,TOML,TEST
from sample import read
from sqlvm_lane import DDL
from api import chat
from author import deny
D=R/'sql-recovery';D.mkdir(exist_ok=True)
def author(n,w,src,prof,retry=False):
 try:
  prompt="""Port the complete supplied workstation report to ONE read-only SQLite 3.40.1 query. There is a single table source_documents(batch_id INTEGER PRIMARY KEY,payload TEXT), each payload valid JSON. Produce columns (batch_id, JSON text of compute(job)), exactly one row per document, any row order and no rows for empty table. The SQL is the substantive engineering artifact; implement ALL domain computations, edge cases, update order, ties, numeric floor rules (SQLite truncates division), JSON types and list order, including mutually dependent phases. Use JSON1, WITH RECURSIVE, normal CTEs and window functions as appropriate. Where feedback/state makes a recursive CTE necessary, encode small arrays/state with json_set, preserve JSON subtype through explicit json() at boundaries. SQL must be standalone, parameter-free, no code extensions, UDFs, DDL, temp tables or shell. SQLite does not permit multiple references to a recursive CTE even inside a subquery; correlated SELECTs must not create circular references. Practical small records; choose a domain-specific relational or recursive realization rather than trying to interpret Python. Return just the complete SQL query, optionally in one sql code fence."""
  info=read(R/'work'/(n+'.info'));message='Original application: '+info.get('idea',n)+'\nExact public Python report:\n'+src+'\nValid public input generator:\n'+prof[:16000];prev=w/'written.sql'
  if retry:message+='\nYour prior query needs correction, actual differential/error:\n'+(w/'native.error').read_text()[-1500:]+'\nPrior query:\n'+prev.read_text()[:40000]
  s,reason,*_=chat([dict(role='system',content=prompt),dict(role='user',content=message)],'d',14800,.35,True,budget=2600);assert reason=='stop';m=re.search(r'```(?:sqlite3?|sql)?\s*\n(.*?)\n```',s,re.S|re.I);q=(m[1] if m else s).strip()
  assert len(q)>230 and len(q)<60000 and re.search(r'(?i)\b(?:with|select)\b',q);write(prev,q+'\n');print(time.strftime('%H:%M:%S'),'direct SQL',n,len(q),flush=True)
 except Exception as e:write(w/'author.error',repr(e))
def build(n,w,src,prof,kind):
 nm=n+'-sqlview';dest=R/'cand'/nm;mod=R/'modules'/n
 try:
  if dest.is_dir():return
  target=w/'written.sql' if kind=='native' else R/'sqlvm'/nm/'report.sql';sql=target.read_text()
  info=read(R/'work'/(n+'.info'));rng=random.Random(int(hashlib.sha256((n+' embedded').encode()).hexdigest()[:15],16));seeds=[rng.randrange(1<<62) for _ in range(11)]
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='sqlite-') as tt:
   t=Path(tt);d=t/'stage';pub=d/'environment/work';sp=d/'tests/spec';cap=t/'out';cap.mkdir()
   for loc in [pub,sp]:write(loc/'semantics.py',src);write(loc/'profiles.py',prof);write(loc/'schema.sql',DDL)
   write(pub/'report.sql',sql);template=(R/'sqlvm.tpl').read_text();template=template.replace("if extra else SEEDS","if extra else SEEDS").replace('[941563240159413,1966101486365,5941267921512,55181396942,719234065145317,812651,14179717113]','[941563240159413,1966101486365,5941267921512,55181396942,719234065145317]').replace('4.0 if capture else 60.0','16.0 if capture or extra else 60.0')
   batch=1 if kind=='paced' else 3;template=template.replace('len(seeds)+1,3','len(seeds)+1,'+str(batch)).replace('seeds[i:i+3]','seeds[i:i+'+str(batch)+']');level=1 if kind=='paced' else 2
   # A second mode is explicit, small valid inputs via the stated original profile, never hidden truncation.
   template=template.replace('__SEEDS__',repr(seeds)).replace('__LEVEL__',str(level));write(d/'tests/verify.py',template);write(d/'tests/test.sh',TEST,0o755)
   name='embed-'+os.urandom(5).hex();cmd=['docker','run','--rm','--name',name,'--read-only','--network','none','--cpus','1','--memory','1600m','--pids-limit','64','--tmpfs','/tmp:rw,size=120m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(pub)+':/work:ro','-v',str(d/'tests')+':/tests:ro','-v',str(cap)+':/capture:rw','python:3.12-slim-bookworm','python3','-B','-c',"import sys;sys.path.insert(0,'/tests');import verify;verify.main(capture=True);verify.main(extra=True)"]
   try:r=subprocess.run(cmd,capture_output=True,timeout=215)
   except subprocess.TimeoutExpired:subprocess.run(['docker','rm','-f',name],capture_output=True);raise ValueError('full preflight exceeded 215s')
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-1150:])
   j=read(cap/'diversity.json');assert j.get('distinct',0)>=4,'reports insufficiently diverse'
   (pub/'report.sql').unlink();shutil.copyfile(cap/'example.json',pub/'example.json');shutil.copyfile(cap/'example-result.json',pub/'example-result.json')
   intro=ast.get_docstring(ast.parse(src)) or '';intro=intro.split('\n\n')[0][:1100]
   if re.search(r'\b(?:PostScript|jq|Ghostscript)\b|/work/',intro,re.I):intro=''
   doc='# '+n.replace('-',' ').title()+' in the inspection database\n\n'+intro+'\n\n'+f"""Implement **/work/report.sql**, a single read-only, parameter-free SQLite 3.40.1 query that computes the report defined by **compute(job) in /work/semantics.py**. The embedded client stores each independent input as JSON text in source_documents(batch_id INTEGER PRIMARY KEY, payload TEXT NOT NULL). The DDL is in /work/schema.sql. This public implementation defines all fields, calculation stages, tie choices and boundary behavior; run it locally to inspect a report.

For each input row return two columns in order: its unchanged integer batch_id and a text value containing the JSON encoding of its computed report. Exactly one row per document; no rows for an empty input. Result row order, column names, JSON object key order and whitespace are immaterial. JSON array order and scalar types (including integer versus real) are significant. Built-in SQLite features, including JSON1, are available with query_only enabled; no application-defined functions, loadable extensions or other tables.

The client processes zero through {batch} documents at a time, each a JSON round-trip of make(seed,level) in /work/profiles.py for nonnegative 63-bit seeds and levels from 1 through {level}. SQL sees only the populated table. The query has 60 CPU seconds per batch. /work/example.json shows a batch with decoded payloads; /work/example-result.json its corresponding [batch_id, decoded_report] pairs.
"""
   write(d/'instruction.md',doc);write(d/'environment/Dockerfile','FROM python:3.12-slim-bookworm\nWORKDIR /work\nCOPY work/ /work/\n');write(d/'task.toml',TOML.replace('__CATEGORY__','data-processing'));write(d/'solution/report.sql',sql);write(d/'solution/solve.sh','#!/bin/bash\nset -euo pipefail\ninstall -m 0644 /solution/report.sql /work/report.sql\n',0o755)
   assert sum(f.stat().st_size for f in d.rglob('*') if f.is_file())<4700000
   if dest.exists():return
   os.rename(d,dest);h=dg(dest);write(R/'work'/(nm+'.info'),json.dumps(dict(fam='sqlvm',slug=nm,idea=info.get('idea',n),core=n)));write(R/'stats'/(nm+'.json'),json.dumps(dict(hash=h,fam='sqlvm',core=n,level=level,sql_method=kind,batch_size=batch,**j)));write(R/'probe'/(nm+'.json'),json.dumps(dict(hash=h,ok=True,kind='independent heterogeneous SQLite batches against actual public Python with 5 different extra seeds',n=5)))
   print(time.strftime('%H:%M:%S'),'qualified',kind,n,j,flush=True)
 except Exception as e:write(w/(kind+'.error'),str(e)[-1250:]);print('SQL revision rejected',kind,n,str(e).replace('\n',' ')[-115:],flush=True)
def main():
 au=set();attempt=set();seen=set();pending={};gp={};rng=random.Random(192)
 with ThreadPoolExecutor(27) as ax,ThreadPoolExecutor(6) as dx:
  while not (R/'SQLREC_STOP').exists():
   pending={k:f for k,f in pending.items() if not f.done()};gp={k:f for k,f in gp.items() if not f.done()};opts=[];writes=[]
   for p in (R/'modules').iterdir():
    n=p.name;nm=n+'-sqlview';w=D/n
    if (R/'cand'/nm).is_dir() or not (p/'semantics.py').is_file() or not (p/'profiles.py').is_file() or deny.search(n):continue
    info=read(R/'work'/(n+'.info'));err=R/'sqlvm'/nm/'error'
    if not err.is_file():continue
    text=err.read_text();rel=info.get('fam')=='releng'
    if n not in pending:
     for kind,file in [('native',w/'written.sql'),('paced',err.parent/'report.sql')]:
      if not file.is_file() or kind=='paced' and not re.search('interrupted|SQL slow|TimeoutExpired|timed out',text):continue
      key=n,kind,file.stat().st_mtime_ns
      if key not in seen:opts.append((rng.random()+rel+(kind=='native'),key,p,w))
    if n not in gp:
     retry=(w/'written.sql').is_file() and (w/'native.error').is_file()
     if retry and (n,'retry') not in au or not (w/'written.sql').is_file() and (n,'initial') not in au:
      writes.append((rng.random()+1.5*rel+.25*(retry),n,p,w,retry))
   for _,key,p,w in sorted(opts,reverse=True):
    if len(pending)>=6:break
    n,kind,_=key
    if n in pending:continue
    w.mkdir(exist_ok=True);seen.add(key);pending[n]=dx.submit(build,n,w,(p/'semantics.py').read_text(),(p/'profiles.py').read_text(),kind)
   for _,n,p,w,retry in sorted(writes,reverse=True)[:max(0,27-len(gp))]:w.mkdir(exist_ok=True);au.add((n,'retry' if retry else 'initial'));gp[n]=ax.submit(author,n,w,(p/'semantics.py').read_text(),(p/'profiles.py').read_text(),retry)
   time.sleep(4)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u sql_recover.py > logs/sql-recovery 2>&1