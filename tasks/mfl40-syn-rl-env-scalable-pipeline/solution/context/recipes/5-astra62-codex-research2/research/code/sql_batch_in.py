"""Exercise the supported SQLite batches with varied row keys and repeated payloads; check against public computation."""
import os,sys,sqlite3,json,time,random,hashlib
from pathlib import Path
sys.path.insert(0,'/work');import profiles,semantics
w=Path('/work');ids=[0,-1,1,2,-2,19,-123,(1<<53)+1,-(1<<53)-1,(1<<63)-1,-(1<<63),(1<<62)-1,-(1<<62)];canon=lambda x:json.dumps(x,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(',',':'));q=(w/'report.sql').read_text();maxl=int(os.getenv('MAX_LEVEL'));r=random.Random(int(os.environ['PANEL_SEED']));plans=json.loads(os.environ['BATCH_PLANS']) if os.environ.get('BATCH_PLANS') else []
if not plans:
 for i in range(30):
  n=[0,1,2,3,2,3,1,3][i%8];pairs=[(r.randrange(1<<63),1+r.randrange(maxl)) for j in range(n)];ks=r.sample(ids,n)
  if i%3==0 and n>1:pairs[-1]=pairs[0]
  plans.append([[k,*v] for k,v in zip(ks,pairs)])
def check(batch,limit):
 db=sqlite3.connect(':memory:');db.executescript((w/'schema.sql').read_text());want={};scope='producer'
 try:
  for k,seed,lev in batch:
   assert 0<=seed<1<<63 and 1<=lev<=maxl;j=json.loads(canon(profiles.make(seed,lev)));v=canon(semantics.compute(json.loads(canon(j))));want[k]=v;db.execute('INSERT INTO source_documents VALUES(?,?)',(k,canon(j)))
  db.commit();db.execute('PRAGMA query_only=ON');t=time.process_time();db.set_progress_handler(lambda:int(time.process_time()-t>limit),10000);got={};scope='answer'
  for row in db.execute(q):
   if len(row)!=2 or type(row[0])!=int or row[0] in got or not isinstance(row[1],(str,bytes)):return 'answer','invalid rows'
   got[row[0]]=canon(json.loads(row[1]))
  if got!=want:return 'answer','row/value differences for keys '+str([k for k in set(got)|set(want) if got.get(k)!=want.get(k)])
 except Exception as e:return ('limit' if isinstance(e,sqlite3.OperationalError) and 'interrupted' in str(e) else scope),type(e).__name__+': '+str(e)[:118]
 finally:db.close()
 return 'pass',''
rows=[];start=time.process_time();cap=float(os.getenv('SCREEN_CPU','32'));each=float(os.getenv('QUERY_CPU','4'))
for i,b in enumerate(plans):
 if time.process_time()-start>cap:break
 status,re=check(b,each)
 if status not in ('pass','limit'):
  second=check(b,each)
  if second!=(status,re):status='unstable'
 rows.append(dict(i=i,batch=b,status=status,diagnostic=re))
print(json.dumps(rows))
