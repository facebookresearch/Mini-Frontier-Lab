cat > repo_guardfix.py <<'PY'
"""Correct demonstrated backwards-compatibility loss from two command dispatchers, preserving all operational corpora."""
from pathlib import Path
import json,os,ast,random,time,tempfile,shutil,subprocess,sys,hashlib
from pack import R,write,dg
from sample import read
from repo_pack import run
from revise import rotate
D=R/'guard-fix';D.mkdir(exist_ok=True)
def main(n,st):
 h=st['hash'];p=R/'cand'/n;w=D/n/h;w.mkdir(parents=True,exist_ok=True);src=(p/'solution/portable.py').read_text();nodes=ast.parse(src).body;guards=[x for x in nodes if isinstance(x,ast.If) and '__main__' in ast.unparse(x.test) and '__name__' in ast.unparse(x.test)];assert len(guards)>=2 and nodes[-1] is guards[-1]
 # Remove only a second main guard in the extension which contains a call to the new command dispatcher.
 lines=src.splitlines(keepends=True);extra=[u for u in guards[:-1] if 'upgrade_main(' in ast.unparse(u)];assert len(extra)==1;u=extra[0];fixed=''.join(lines[:u.lineno-1]+lines[u.end_lineno:]);compile(fixed,n,'exec');assert src!=fixed
 parent=R/'cand'/st['base'];slug=next(z.name for z in (p/'environment/work/archive').iterdir() if z.name!='released.c.gz');old=parent/'environment/work/archive'/slug
 with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
  t=Path(tmp);d=t/'stage';shutil.copytree(p,d);pub=d/'environment/work';test=d/'tests';sol=d/'solution';mod=t/'model';mod.mkdir();write(mod/'legacy.py',fixed);run('lab-archive-compiler',[(mod,'/source','rw')],['bash','-c','''set -eu
cython -3 --embed -X binding=True,infer_types=False,embedsignature=False,emit_code_comments=False /source/legacy.py -o /tmp/legacy.c
cc -O1 -s $(python3-config --includes) /tmp/legacy.c $(python3-config --embed --ldflags) -o /source/archive.native
gzip -nc /tmp/legacy.c > /source/released.c.gz'''],100)
  # Compare the original command on all old workflows under the same appliance, not just a guessed example.
  check='''import sys,json,random,shutil;from pathlib import Path
sys.path.insert(0,'/tests');import verify;import old_release_cases
random.seed(938471);jobs=list(old_release_cases.cases());verify.stage(True);new=[verify.run(x,True) for x in jobs];q=verify.ROOT/verify.CMD[1:];shutil.copyfile('/old',q);q.chmod(0o755);old=[verify.run(x,True) for x in jobs];print(json.dumps({'cases':len(jobs),'different':[i for i,(a,b) in enumerate(zip(old,new)) if a!=b]}))'''
  binds=[(test,'/tests','ro'),(pub,'/work','ro'),(old,'/old','ro')];before=json.loads(run('lab-portable',binds,['python3','-B','-c',check],180,True));assert before['different'],before
  for a in [pub/'archive'/slug,test/'archive.native']:shutil.copy2(mod/'archive.native',a)
  shutil.copy2(mod/'released.c.gz',pub/'archive/released.c.gz');write(sol/'portable.py',fixed)
  after=json.loads(run('lab-portable',binds,['python3','-B','-c',check],180,True));assert not after['different'],after
  # The unedited original examples and new release examples must remain literally truthful.
  examples=json.loads(run('python:3.12-slim-bookworm',[(pub,'/work','ro'),(R/'demo_inside.py','/demos.py','ro')],['python3','-B','/demos.py'],125));assert examples and all(not x.get('issues') for x in examples),examples
  path='/work/src/'+slug+'.py';srcfile=pub/'src'/(slug+'.py');existing=srcfile.read_bytes();srcfile.write_text(fixed);numeric=json.loads(run('lab-portable',binds,['python3','-B','-c','import sys;sys.path.insert(0,"/tests");import verify;verify.main(capture=True)'],230,True));srcfile.write_bytes(existing)
  assert dg(p)==h and rotate(p,d,h);nh=dg(p);meta=dict(old=h,new=nh,old_compatibility=before,new_compatibility=after,public_demos=len(examples),verifier=numeric,removed_lines=[u.lineno,u.end_lineno]);write(w/'measured.json',json.dumps(meta));st.update(hash=nh,prior=h,dispatch_fix=meta,**numeric);write(R/'stats'/(n+'.json'),json.dumps(st));write(R/'probe'/(n+'.json'),json.dumps(dict(hash=nh,ok=True,kind='full native/portable plus old release workflow regression and public demonstrations',**meta)));print(time.strftime('%H:%M:%S'),'restored',n,before,after,numeric,flush=True)
if __name__=='__main__':
 for f in (R/'stats').glob('*.json'):
  st=read(f);n=f.stem;h=st.get('hash');v=read(R/'demorun'/f.name)
  if st.get('fam')=='repo' and h and v.get('ok') is False and v.get('hash')==h:
   try:main(n,st)
   except Exception as e:print('withheld',n,str(e)[:450],flush=True)
PY
python3 -u repo_guardfix.py > logs/repo-guardfix 2>&1