"""Normalize possible field records and demonstrate actual new-command data flow by tracing file reads."""
import json,os,sys,base64,gzip,shutil,tempfile,subprocess,hashlib,random,copy
from pathlib import Path
sys.path.insert(0,'/cases');from cases import cases
prog=os.environ['APP'];cmds=set(json.loads(os.environ['NEW']));out=Path('/out')
def payload(v):
 if v is None:return b''
 if isinstance(v,(bytes,bytearray)):return bytes(v)
 if isinstance(v,str):return v.encode()
 return json.dumps(v,ensure_ascii=False,allow_nan=False).encode()
def b64(b):return base64.b64encode(b).decode()
def prepare(f):
 fs={}
 for k,v in f.get('files',{}).items():
  z=Path(k);assert z.parts and not z.is_absolute() and '..' not in z.parts;fs[k]=payload(v)
 aa=[]
 for step in f['steps']:
  a=[str(k) for k in step.get('args',[])];x=a[0].rsplit('/',1)[-1] if a else ''
  if x in (prog,prog+'.py','legacy.py'):a=a[1:]
  if a and a[0] in ('python3','python') and len(a)>1 and a[1].rsplit('/',1)[-1] in (prog,prog+'.py','legacy.py'):a=a[2:]
  aa.append((a,payload(step.get('stdin',''))))
 assert 0<len(aa)<=14 and sum(len(v) for v in fs.values())<600000
 return {'name':str(f.get('name','field'))[:90],'files':fs,'steps':aa}
def snap(w):return {p.relative_to(w).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in w.rglob('*') if p.is_file() and not p.is_symlink() and p.stat().st_size<4000000}
def trial(f):
 tags=[];effects=[];written={};flow=0;newops=set()
 with tempfile.TemporaryDirectory() as tmp:
  t=Path(tmp);os.chown(t,65534,65534);w=t/'job';w.mkdir();os.chown(w,65534,65534)
  for k,b in f['files'].items():
   p=w/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
   for z in [p,*p.parents]:
    if z==w:break
    os.chown(z,65534,65534)
  for a,b in f['steps']:
   log=t/'reads';log.unlink(missing_ok=True);old=snap(w)
   r=subprocess.run([sys.executable,'-B','/reader.py',*a],cwd=w,input=b,capture_output=True,timeout=6,user=65534,group=65534,extra_groups=(),env={'APP':prog,'LOG':str(log),'HOME':str(w),'LC_ALL':'C.UTF-8','TZ':'UTC','PYTHONHASHSEED':'0','PYTHONDONTWRITEBYTECODE':'1','PATH':'/usr/local/bin:/usr/bin:/bin'})
   if r.returncode:return None,(a,r.returncode,(r.stderr+r.stdout)[:280].decode(errors='replace'))
   rd=set(json.loads(log.read_text())) if log.exists() else set();aft=snap(w);ch={k:v for k,v in aft.items() if old.get(k)!=v};tag=a[0] if a else ''
   if tag in cmds:
    newops.add(tag);flow+=int(any(k in written and written[k]!=tag for k in rd));written.update({k:tag for k in ch})
   tags.append((tag,sorted(rd),sorted(ch)));effects.append((hashlib.sha256(r.stdout).hexdigest(),ch,sorted(old.keys()-aft.keys())))
  if not newops:return None,('no_new_commands',)
  return (hashlib.sha256(json.dumps(effects,sort_keys=True).encode()).hexdigest(),int(len(newops)>=2 and flow>0),tags),None
def main():
 records=[];bad=[];traces=[];seen=set();pairs=0;random.seed(938471)
 def add(f):
  nonlocal pairs
  try:
   obs,why=trial(f)
   if obs is None:
    if len(bad)<10:bad.append(str(why)[:460])
    return
   key,flow,tags=obs
   if key in seen:return
   seen.add(key);records.append(f);pairs+=flow;traces.append((f,tags))
  except Exception as e:
   if len(bad)<10:bad.append(str(e)[:300])
 it=iter(cases())
 for i in range(55):
  try:f=next(it)
  except StopIteration:break
  except Exception as e:bad.append(str(e)[:250]);break
  try:g=prepare(f);add(g)
  except Exception as e:bad.append(str(e)[:180])
 # Join known successful workflows by wiring one actually produced file into a different command's measured read operand.
 g=random.Random(456117);opts=[]
 if pairs<5:
  for f,ts in traces:
   for h,hs in traces:
    for i,(op,rd,ch) in enumerate(ts):
     if op not in cmds:continue
     for j,(nextop,reads,_) in enumerate(hs):
      if nextop not in cmds or op==nextop:continue
      for dst in ch:
       for src in reads:
        if src not in h['files'] or src not in h['steps'][j][0]:continue
        merged=dict(h['files']);merged.pop(src,None);merged.update(f['files'])
        args,stdin=h['steps'][j];args=[dst if v==src else v for v in args]
        k={'name':'handoff-'+str(i)+'-'+f['name']+'-'+h['name'],'files':merged,'steps':f['steps'][:i+1]+[(args,stdin)]}
        opts.append((2*(dst==src)+1*(Path(dst).suffix==Path(src).suffix)+g.random(),k))
  for _,f in sorted(opts,key=lambda x:-x[0])[:100]:
   add(f)
   if pairs>=6 and len(records)>=12:break
 metrics=dict(success=len(records),dataflow_pairs=pairs,actual_rejections=bad[:10],join_candidates=len(opts));(out/'workflow.json').write_text(json.dumps(metrics))
 assert len(records)>=9 and pairs>=4,metrics
 data=[{'name':f['name'],'files':{k:b64(v) for k,v in f['files'].items()},'steps':[{'args':a,'stdin':b64(b)} for a,b in f['steps']]} for f in records[:50]]
 z=b64(gzip.compress(json.dumps(data).encode(),mtime=0));assert len(z)<1800000
 (out/'cases.py').write_text('import base64,json,gzip\nDATA='+repr(z)+'''\ndef cases():
    for f in json.loads(gzip.decompress(base64.b64decode(DATA))):
        yield {'name':f['name'],'files':{k:base64.b64decode(b) for k,b in f['files'].items()},'steps':[{'args':s['args'],'stdin':base64.b64decode(s['stdin'])} for s in f['steps']]}
''')
if __name__=='__main__':main()
