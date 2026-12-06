from pathlib import Path
import os,json,sys,re,time,shutil,random,traceback
from concurrent.futures import ThreadPoolExecutor
from api import chat
from pack import dg
R=Path('/tmp/lab')
def material(p):
 out=[]
 def f(file):
  if file.suffix=='.gz':
   import gzip
   try:
    with gzip.open(file,'rt') as inp:s='Gzip-compressed dataset; first 2000 characters:\n'+inp.read(2000)
   except Exception:s='Compressed binary file, '+str(file.stat().st_size)+' bytes'
  elif file.suffix=='.bin':s='(binary; hex prefix) '+file.read_bytes()[:160].hex()
  else:
   try:s=file.read_text()
   except UnicodeDecodeError:s='Binary file, '+str(file.stat().st_size)+' bytes; hex preview: '+file.read_bytes()[:160].hex()
  if file.name in ('example.json','example-result.json') and len(s)>2500:s=s[:2000]+f' ... (example preview; {len(s)} chars)'
  if len(s)>65000:s=s[:63000]+f' ... (file {len(s)} chars)'
  return s
 files=[p/'instruction.md',*sorted((p/'environment').rglob('*')),*sorted((p/'solution').rglob('*')),p/'tests/test.sh',p/'tests/verify.py',p/'task.toml']
 if (p/'tests/expected-digests.json').exists():files.append(p/'tests/expected-digests.json')
 for d in files:
  if d.is_file():out.append(str(d.relative_to(p))+':\n'+f(d))
 for d in (p/'tests/spec').glob('*'):
  if d.is_file():
   same=(p/'environment/work'/d.name).exists() and (p/'environment/work'/d.name).read_bytes()==d.read_bytes()
   out.append(str(d.relative_to(p))+(': identical to public environment/work/'+d.name if same else ':\n'+f(d)))
 # Other methods may include extra code artifacts.
 other=[f for f in sorted((p/'tests').rglob('*')) if f.is_file() and f not in files and 'spec' not in f.relative_to(p).parts]
 for d in other:out.append(str(d.relative_to(p))+':\n'+f(d))
 return '\n\n'.join(out)
def read(p,fallback={}):
 try:return json.loads(p.read_text())
 except Exception:return fallback
def getjson(s):
 try:return json.loads(s)
 except Exception:
  obj=None
  for m in re.finditer(r'\{',s):
   try:
    v,n=json.JSONDecoder().raw_decode(s[m.start():])
    if type(v)==dict and 'ok' in v:obj=v
   except Exception:continue
  if obj is None:raise ValueError('malformed response '+s[-200:])
  return obj
def work(p,h,engine='d',store='qa'):
 try:
  t=time.time();msg=material(p)
  s,reason,u,_=chat([dict(role='system',content=(R/'prompts/auditor').read_text()),dict(role='user',content=msg)],engine,7400,.15,True,budget=3500)
  q=getjson(s);assert type(q['ok'])==bool and type(q['hard'])==int
  q.update(hash=h,seconds=round(time.time()-t),tokens=u.get('completion_tokens'))
  tmp=R/store/(p.name+'.tmp');tmp.write_text(json.dumps(q));tmp.replace(tmp.with_suffix('.json'))
  print(time.strftime('%H:%M:%S'),p.name,q['ok'],q['hard'],str(q.get('issues'))[:240],flush=True)
 except Exception as e:print('audit error',p.name,str(e)[:180],flush=True)
def main():
 workers=int(sys.argv[1]) if len(sys.argv)>1 else 44;engine=sys.argv[2] if len(sys.argv)>2 else 'd';store=sys.argv[3] if len(sys.argv)>3 else 'qa'
 (R/store).mkdir(exist_ok=True);pending={};rng=random.Random(154)
 with ThreadPoolExecutor(workers) as ex:
  while not (R/'AUDIT_STOP').exists():
   pending={n:f for n,f in pending.items() if not f.done()}
   opts=[]
   for p in (R/'cand').iterdir():
    st=read(R/'stats'/(p.name+'.json'))
    h=st.get('hash')
    if not h or (p.name,h) in pending or read(R/store/(p.name+'.json')).get('hash')==h:continue
    opts.append((rng.random(),p,h))
   opts.sort(key=lambda t:t[0]);cap=workers
   for _,p,h in opts[:max(0,cap-len(pending))]:pending[p.name,h]=ex.submit(work,p,h,engine,store)
   time.sleep(2.5)
if __name__=='__main__':main()
