cat > /tmp/lab/repo_pack.py <<'PY'
"""Restore an older source repository to a complete maintenance release with inferred and tested cross-command features."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile,os,sys,time,re,shutil,subprocess,json,random,hashlib,ast,textwrap,traceback
from pack import R,write,dg,TOML,TEST
from repo_author import D,split
from sample import read
from manual_lane import pkg
def run(image,bind,command,limit=170,base=None):
 name='maint-'+os.urandom(5).hex()
 cmd=['docker','run','--rm','--name',name,'--network','none','--cpus','1','--memory','1800m','--pids-limit','96','--read-only','--tmpfs','/tmp:rw,exec,size=220m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0']
 for path,mount,mode in bind:cmd+=['-v',str(path)+':'+mount+':'+mode]
 if base:cmd.remove('--read-only')
 try:r=subprocess.run(cmd+[image,*command],capture_output=True,timeout=limit)
 except subprocess.TimeoutExpired:subprocess.run(['docker','rm','-f',name],capture_output=True);raise ValueError('release capture timed out')
 if r.returncode:raise ValueError((r.stdout+r.stderr).decode(errors='replace')[-1250:])
 return r.stdout.decode()
def build(w):
 try:
  parent=read(w/'source.json');pn=parent['parent'];oc=parent['core'];n=pn[:-9]+'-release-repair';dest=R/'cand'/n
  if dest.is_dir():return
  p=R/'cand'/pn;assert p.is_dir();pub0=p/'environment/work';binary=next(x for x in (pub0/'archive').iterdir() if x.is_file() and x.name!='released.c.gz');slug=binary.name
  src=(p/'solution/portable.py').read_text();pre,old=split(src);ext=(w/'increment.py').read_text()
  ext=re.sub(r'(?m)^from __future__ import [^\n]*\n','',ext)
  commands=read(w/'commands.json');assert all(x.isascii() for x in commands)
  combined=pre+'\n\n'+ext+'\n\nif __name__ == "__main__":\n    import sys as _release_sys\n    if len(_release_sys.argv)>1 and _release_sys.argv[1] in UPGRADE_COMMANDS:\n        raise SystemExit(upgrade_main(_release_sys.argv[1:]))\n    else:\n'+textwrap.indent(old,'        ')+'\n';compile(combined,slug,'exec')
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='maintain-') as td:
   t=Path(td);d=t/'stage';pub=d/'environment/work';test=d/'tests';mod=t/'model';cas=t/'new-workflows';cap=t/'cap'
   for x in [pub,test,mod,cas,cap]:x.mkdir(parents=True)
   write(mod/'legacy.py',combined);write(cas/'cases.py',(w/'cases.py').read_text())
   # Exact native release built from the self-contained updated program.
   run('lab-archive-compiler',[(mod,'/source','rw')],['bash','-c',"""set -eu
cython -3 --embed -X binding=True,infer_types=False,embedsignature=False,emit_code_comments=False /source/legacy.py -o /tmp/legacy.c
cc -O1 -s $(python3-config --includes) /tmp/legacy.c $(python3-config --embed --ldflags) -o /source/archive.native
gzip -nc /tmp/legacy.c > /source/released.c.gz"""],limit=130)
   # Snapshot generation runs the actual CLI on independent workflows, with unprivileged callers.
   demos=json.loads(run('python:3.12-slim-bookworm',[(mod,'/program','ro'),(cas,'/cases','ro'),(R/'harvest_demo.py','/show.py','ro')],['python3','-B','/show.py'],120))
   assert demos['successful']>=9 and demos['distinct']>=8,'poor new operational coverage'
   shutil.copytree(pub0,pub,dirs_exist_ok=True);(pub/'FIELD_GUIDE.md').unlink(missing_ok=True)
   shutil.copyfile(mod/'archive.native',pub/'archive'/slug);(pub/'archive'/slug).chmod(0o755);shutil.copyfile(mod/'released.c.gz',pub/'archive/released.c.gz')
   for i,(fi,out) in enumerate(demos['examples'][:3],1):
    sub=pub/('release-case-'+str(i));pkg.make_example(sub,slug,fi,out)
    guide=(sub/'EXAMPLE.md').read_text().replace('/usr/local/bin/'+slug,'/work/archive/'+slug).replace('/work/example','/work/release-case-'+str(i)+'/example')
    write(sub/'EXAMPLE.md',guide)
   docs=(w/'release.md').read_text().strip();write(pub/'RELEASE.md',docs+'\n')
   path='/work/src/'+slug+'.py';write(pub/'src'/(slug+'.py'),src);write(d/'solution/portable.py',combined);write(d/'solution/solve.sh','#!/bin/bash\nset -euo pipefail\ninstall -m 0644 /solution/portable.py '+path+'\n',0o755)
   # Official verifier has no knowledge of a planted answer. Run the native maintenance release every time.
   for fn in ['archive.native','start.py','comparison.py']:
    shutil.copyfile(mod/fn if fn=='archive.native' else p/'tests'/fn,test/fn)
   basever=(R/'archive_verify.tpl').read_text().replace('__SLUG__',slug).replace('/work/portable.py',path)
   write(test/'verify.py',basever);write(test/'test.sh',TEST,0o755);write(d/'task.toml',TOML.replace('__CATEGORY__','software-engineering'));write(d/'environment/Dockerfile',(R/'build-portable/Dockerfile').read_text()+'WORKDIR /work\nCOPY work/ /work/\n')
   shutil.copyfile(w/'cases.py',test/'new_release_records.py')
   # Validate real successful semantic results and multi-command workflows; baseline old source must differ.
   write(test/'cases.py','from new_release_records import cases\n')
   write(pub/'src'/(slug+'.py'),src)
   trial="""import sys,json,random,hashlib;sys.path.insert(0,'/tests');import verify
random.seed(938471);records=list(verify.cases());commands=set(%r);assert 9<=len(records)<=60
verify.stage(True);jobs=[];seen=set();answers=[];pairs=0
for i,f in enumerate(records):
    o=verify.run(f,True)
    if not o or any(x[0]!=0 for x in o):continue
    ins=f.get('files',{});sg=[(x[1],[(k,y) for k,y in sorted(x[2].items()) if k not in ins or y!=verify.normalized(verify.raw(ins[k]))]) for x in o]
    d=hashlib.sha256(repr(sg).encode()).digest()
    if d in seen:continue
    seen.add(d);jobs.append(i);answers.append(o);steps={r.get('args',[''])[0] for r in f['steps'] if r.get('args')}
    if len(steps&commands)>=2:pairs+=1
assert len(jobs)>=9 and pairs>=4,('distinct newly successful workflows or actual two-command workflows:',len(jobs),pairs)
verify.stage(False);diff=sum(verify.run(records[i],False)!=v for i,v in zip(jobs,answers))
assert diff>=8,('baseline differed on only',diff)
print(json.dumps(dict(indices=jobs,pairs=pairs,baseline_diff=diff)))""" % commands
   binds=[(test,'/tests','ro'),(pub,'/work','ro')]
   measured=json.loads(run('lab-portable',binds,['python3','-B','-c',trial],185,True));idx=measured['indices']
   # Combine original workflows and the new actual cross-release cases; source-only drop-in must match both.
   for x in (p/'tests').glob('*.py'):
    if x.name in ('start.py','verify.py','comparison.py'):continue
    shutil.copyfile(x,test/('old_release_cases.py' if x.name=='cases.py' else x.name))
   write(test/'cases.py',"from old_release_cases import cases as original\nfrom new_release_records import cases as changed\n\ndef cases():\n    yield from original()\n    yield from (r for i,r in enumerate(changed()) if i in "+repr(set(idx))+")\n")
   write(pub/'src'/(slug+'.py'),combined)
   z=json.loads(run('lab-portable',binds,['python3','-B','-c',"import sys;sys.path.insert(0,'/tests');import verify;verify.main(capture=True)"],230,True))
   write(pub/'src'/(slug+'.py'),src)
   note_first=docs.split('\n\n');overview='\n\n'.join(a for a in note_first[:3] if not a.lstrip().startswith('#'))[:1200]
   names=', '.join('`'+a+'`' for a in commands);examples=', '.join('`/work/'+str(x.relative_to(pub))+'`' for x in sorted(pub.rglob('EXAMPLE.md')))
   doc=f"""# Restore the {slug} maintenance release

The old editable source is **{path}**. Update it to implement the maintenance release of this utility. The new commands are {names}. Preserve other observable behavior of the released command. The deliverable is the updated standalone Python 3.12 module at that same path.

{overview}

**/work/RELEASE.md** describes the new features, their operands, record formats and interactions. The exact maintenance release is installed at **/work/archive/{slug}**; you can run it locally on any arguments, input records and initial files. Its complete generated C translation unit is at **/work/archive/released.c.gz**, readable with `gzip -dc /work/archive/released.c.gz`. These specify all compatibility choices including subcommands, failure behavior, order, defaults, ties and file bytes. The existing Python file gives a working starting point for the older release. Worked examples for the application and maintenance workflows are in {examples}.

Implement the complete local command behavior for valid input files in the supported formats, including supported multi-invocation workflows and the release's error handling. Input and output paths are relative to the current working directory; inputs fit in memory and do not depend on external services, devices or the current date. You may use the Python standard library. The deployment appliance stages only your source as /usr/local/bin/{slug}, with argv[0] set to that path, and uses the Python interpreter and launcher in /work/start.py. The process runs as an ordinary user with working directory /job, writable /tmp, TZ=UTC and LC_ALL=C.UTF-8. Processes cannot run external programs, use ctypes to load native code, or access the vendor binary or network. Successive invocations in one job see earlier file changes; different jobs start clean. Each invocation has 75 seconds to finish.

Match the archived exit status, stdout and working-directory tree after each invocation, including relative names, directories, file contents and symlink targets. File modes, timestamps and stderr are not compared. **/work/comparison.py** gives the exact equivalence for file contents and stdout: JSON object order and whitespace are immaterial; non-JSON UTF-8 text ignores trailing LF characters; binary data are compared byte for byte. Use the archived release freely during development.
"""
   write(d/'instruction.md',doc);fs=[f for f in d.rglob('*') if f.is_file()];assert len(fs)<=190 and sum(f.stat().st_size for f in fs)<4750000
   if dest.exists():return
   os.rename(d,dest);h=dg(dest);meta=dict(fam='repo',hash=h,core=oc,archive_docs=True,added_commands=commands,base=pn,extended=len(idx),both_commands=measured['pairs'],baseline_diff=measured['baseline_diff'],**z)
   write(R/'stats'/(n+'.json'),json.dumps(meta));info=read(R/'work'/(pn+'.info'));write(R/'work'/(n+'.info'),json.dumps(dict(fam='repo',slug=n,core=oc,idea=info.get('idea',oc)+'; '+', '.join(commands)+' maintenance release')))
   write(R/'probe'/(n+'.json'),json.dumps(dict(ok=True,hash=h,n=len(idx),kind='successful new native workflows, older source differs, independently replayed updated source',**measured)))
   print(time.strftime('%H:%M:%S'),'restoration',n,meta['extended'],meta['both_commands'],meta['baseline_diff'],flush=True)
 except Exception as e:write(w/'pack.error',traceback.format_exc()[-2400:]);print('restore reject',w.name,str(e).replace('\n',' ')[-150:],flush=True)
def main():
 seen=set();pending={};rng=random.Random(146)
 with ThreadPoolExecutor(7) as ex:
  while not (R/'REPOPACK_STOP').exists():
   pending={n:f for n,f in pending.items() if not f.done()};opts=[]
   for f in D.glob('*/cases.py'):
    n=f.parent.name;key=n,f.stat().st_mtime_ns
    if key not in seen and n not in pending and not (R/'cand'/(n[:-9]+'-release-repair')).is_dir():opts.append((rng.random(),key,f.parent))
   for _,key,w in sorted(opts)[:max(0,7-len(pending))]:seen.add(key);pending[w.name]=ex.submit(build,w)
   time.sleep(3)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u repo_pack.py > logs/repo-pack 2>&1