cat > profile_restore_in.py <<'PY'
"""Reject any repair that changes a successful original field job; rerun the specific exception on its actual seed."""
from pathlib import Path
import sys,json,time,random,os,copy
sys.path.insert(0,'/src');import original,profiles,semantics
sel=json.loads(Path('/examples').read_text());lev=int(os.environ['MAX_LEVEL']);action=os.environ['ACTION'];canon=lambda j:json.dumps(j,ensure_ascii=True,allow_nan=False,separators=(',',':'),sort_keys=True)
if action=='anchors':
 anchors={};fail=[]
 for k in range(1,lev+1):
  for s in range(128):
   try:j=original.make(s,k);canon(semantics.compute(json.loads(canon(j))))
   except Exception:continue
   anchors[k]=s;break
  assert k in anchors,('no anchor',k)
 for plan in sel:
  for key,s,k in plan:
   try:original.make(s,k)
   except ValueError as e:
    if 'empty range' in str(e):fail.append((s,k,str(e)))
 assert fail,'the reported reference failure was not an empty producer interval';print(json.dumps(dict(anchors=anchors,fail=fail)));raise SystemExit
r=random.Random(3224936);jobs=[(v[1],v[2]) for a in sel for v in a]+[(r.randrange(1<<63),1+i%lev) for i in range(512)];good=0;fixed=0;effects=set();start=time.process_time()
for s,k in jobs:
 try:old=original.make(s,k);oid=canon(old)
 except ValueError as e:
  if 'empty range' not in str(e):raise
  oid=None
 new=profiles.make(s,k);nid=canon(new);assert nid==canon(profiles.make(s,k));v=canon(semantics.compute(json.loads(nid)));effects.add(nid)
 if oid is None:fixed+=1
 else:assert oid==nid,'changed a previously defined seed';good+=1
 if time.process_time()-start>20:break
assert good>=24 and fixed and len(effects)>=8
print(json.dumps(dict(original_success_unchanged=good,empty_ranges_rescued=fixed,distinct=len(effects))))
PY
cat > profile_restore.py <<'PY'
"""Totalize a broken public input producer only on demonstrated previously undefined seeds, preserving every successful call."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sample import read
from pack import R,write,dg
from revise import rotate
import tempfile,shutil,re,time,json,os,subprocess
D=R/'profile-recovery';D.mkdir(exist_ok=True)
def repair(p,h,obs):
 n=p.name;st=read(R/'stats'/(n+'.json'));w=D/n/h;w.mkdir(parents=True,exist_ok=True);bad=[r['batch'] for r in obs['rows'] if r['status']=='producer' and 'empty range' in r['diagnostic']]
 if not bad or st.get('hash')!=h or dg(p)!=h:return
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
   t=Path(tmp);d=t/'task';shutil.copytree(p,d);pub=d/'environment/work';test=d/'tests';f=pub/'profiles.py';g=test/'spec/profiles.py';assert f.read_bytes()==g.read_bytes();src=f.read_text();m=re.search(r'(?m)^def make\((\w+),\s*(\w+)\)\s*:',src);assert m and len(re.findall(r'(?m)^def make\(',src))==1
   lev=int(re.search(r'(?m)^MAX_LEVEL\s*=\s*(\d+)',(test/'verify.py').read_text())[1]);modules=t/'src';modules.mkdir();shutil.copyfile(f,modules/'original.py');shutil.copyfile(f,modules/'profiles.py');shutil.copyfile(pub/'semantics.py',modules/'semantics.py');write(t/'examples',json.dumps(bad));
   def proof(a):
    cmd=['docker','run','--rm','--read-only','--network','none','--cpus','1','--memory','1g','--pids-limit','45','--tmpfs','/tmp:rw,size=70m','-e','PYTHONDONTWRITEBYTECODE=1','-e','MAX_LEVEL='+str(lev),'-e','ACTION='+a,'-v',str(R/'profile_restore_in.py')+':/test.py:ro','-v',str(t/'examples')+':/examples:ro','-v',str(modules)+':/src:ro','python:3.12-slim-bookworm','python3','-B','/test.py'];r=subprocess.run(cmd,capture_output=True,timeout=87);assert r.returncode==0,r.stderr[-300:];return json.loads(r.stdout)
   baseline=proof('anchors');anchors={int(k):v for k,v in baseline['anchors'].items()};v=src[:m.start()]+src[m.start():].replace('def make(','def _draw(',1)+'''\n\n# Every successful draw is preserved; empty integer intervals represent rejected draws.\ndef make(seed, scale):\n    candidate = seed\n    for _ in range(9):\n        try:\n            return _draw(candidate, scale)\n        except ValueError as err:\n            if 'empty range' not in str(err):\n                raise\n        candidate = (candidate + 0x517cc1b727220a95) % (1 << 63)\n    return _draw('''+repr(anchors)+'''[scale], scale)\n''';write(modules/'profiles.py',v);measured=proof('repaired');write(f,v);write(g,v);assert f.read_bytes()==g.read_bytes();
   # Compare the real preserved solution to each now-defined formerly unsupported input, in addition to all earlier tests.
   shutil.copyfile(R/'deployment_batches.tpl',test/'production_batches.py');write(test/'operational-batches.json',json.dumps(bad)+'\n');sh=test/'test.sh';text=sh.read_text();assert text.count('/tests/verify.py; then')==1;write(sh,text.replace('/tests/verify.py; then','/tests/verify.py && PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -B /tests/production_batches.py; then'),0o755)
   instr=d/'instruction.md';write(instr,instr.read_text().rstrip()+'\n\nIn the public workload producer, an empty integer sampling interval rejects that draw. `make` tries subsequent deterministic seeds at the same level, as defined in /work/profiles.py, with a valid per-level fallback after nine rejected draws. Previously successful first draws are returned directly. Batch IDs may use the complete signed 64-bit SQLite INTEGER range; two IDs may carry identical payloads.\n');temp_pub=t/'worker';shutil.copytree(pub,temp_pub);img='rsi-task-'+dg(p/'environment')[:24]+':v1';cmd=['docker','run','--rm','--network','none','--cpus','1','--memory','1g','--pids-limit','60','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(temp_pub)+':/work:rw','-v',str(test)+':/tests:ro','-v',str(d/'solution')+':/solution:ro',img,'bash','-c','set -eu\nbash /solution/solve.sh\npython3 -B /tests/verify.py\npython3 -B /tests/production_batches.py'];r=subprocess.run(cmd,capture_output=True,timeout=165);assert r.returncode==0,r.stderr[-360:]
   assert dg(p)==h and rotate(p,d,h);nh=dg(p);cert=dict(prior=h,new=nh,measured=measured,failing_seeds=baseline['fail'],new_client_batches=len(bad),anchors=anchors);write(w/'results.json',json.dumps(cert));st.update(hash=nh,prior=h,profile_repair=True);write(R/'stats'/(n+'.json'),json.dumps(st));write(R/'probe'/(n+'.json'),json.dumps(dict(hash=nh,ok=True,kind='exact original and previously undefined client batches pass with unchanged source behavior',certificate=cert)));print(time.strftime('%H:%M:%S'),'restored profile',n,measured,flush=True)
 except Exception as e:write(w/'error',str(e)[-400:]);print('profile repair withheld',n,str(e)[-180:],flush=True)
def main():
 seen=set();pd={}
 with ThreadPoolExecutor(5) as ex:
  while not (R/'SQLATTACH_STOP').exists():
   pd={n:x for n,x in pd.items() if not x.done()}
   for f in (R/'sql-batches').glob('*/*/reference.json'):
    j=read(f);n=j.get('task');h=j.get('hash');
    if not h or n in pd or (n,h) in seen or len(pd)>=5 or not any(r['status']=='producer' and 'empty range' in r['diagnostic'] for r in j['rows']):continue
    seen.add((n,h));pd[n]=ex.submit(repair,R/'cand'/n,h,j)
   time.sleep(5)
if __name__=='__main__':main()
PY
python3 -u profile_restore.py > logs/profile-restore 2>&1