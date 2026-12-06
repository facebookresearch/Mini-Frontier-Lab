import concurrent.futures as F, gzip,json,os,re,shutil,subprocess,time,traceback
from pathlib import Path
from package import ROOT,OUTPUT,TOML,TESTSH,write,safepath
from sections import parse
from base import recipe,ensure,accessible
def build(slug,overwrite=False,*,data=None,destination=OUTPUT,workspace=None):
    final=destination/slug
    if final.exists() and not overwrite:return
    if data is None:data=(ROOT/'rawrepo'/(slug+'.txt')).read_text()
    items=parse(data)
    if 'TICKET' not in items or 'FILE test/scenarios.py' not in items:
        raise ValueError("Missing TICKET or FILE test/scenarios.py section")
    work=(workspace or ROOT/'work')/slug
    if work.exists():shutil.rmtree(work)
    project=work/'environment/project';fixed=work/'solution/fixed';tests=work/'tests'
    for k,s in items.items():
        if not k.startswith('FILE '):continue
        name=k[5:].strip().strip('`')
        if name.startswith('project/'):parent,sub=project,name[8:]
        elif name.startswith('fixed/'):parent,sub=fixed,name[6:]
        elif name.startswith('test/'):parent,sub=tests,name[5:]
        else:raise ValueError(f"Unknown file section {name}")
        target=safepath(parent,sub)
        if parent==tests and sub=="support.py":
            continue
        if parent==tests and sub in ('verify.py','test.sh','expected.json','expected.json.gz'):raise ValueError(f"Reserved verifier name {sub}")
        write(target,s,0o755 if s.startswith('#!') else 0o644)
    if not project.is_dir() or not fixed.is_dir():raise ValueError("Missing project or fixed files")
    merged=work/'_resolved'
    shutil.copytree(project,merged);shutil.copytree(fixed,merged,dirs_exist_ok=True)
    compile((tests/'scenarios.py').read_text(),'scenarios.py','exec')
    write(tests/'verify.py',(ROOT/'repo_driver.py').read_text())
    write(tests/'support.py',(ROOT/'repo_support.py').read_text())
    profile=(ROOT/'profiles'/slug).read_text().strip()
    image=ensure(profile)
    cmd=['docker','run','--rm','--network=none','--read-only','--memory=1800m','--pids-limit=300','--cpus=2.0','--tmpfs','/tmp:rw,exec,mode=1777,size=840m',
         '-v',f'{tests}:/tests:ro','-v',f'{merged}:/work:ro','-v',f'{ROOT}/repo_capture.py:/capture.py:ro',
         '-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1',image,'python3','/capture.py']
    result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=235)
    if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace')[-3200:] or f"capture exit {result.returncode}")
    observed=json.loads(result.stdout)
    gold=json.dumps(observed,indent=1,allow_nan=False).encode()+b'\n'
    if len(gold)>180000:write(tests/'expected.json.gz',gzip.compress(gold,mtime=0))
    else:write(tests/'expected.json',gold)
    shutil.rmtree(merged)
    write(tests/'test.sh',TESTSH,0o755)
    write(work/'environment/Dockerfile',recipe(profile)+accessible(profile)+'WORKDIR /work\nCOPY project/ /work/\n')
    write(work/'solution/solve.sh','#!/bin/sh\nset -eu\ncp -a /solution/fixed/. /work/\n',0o755)
    write(work/'instruction.md',items['TICKET'].rstrip()+'\n\nThe repository is installed in `/work`. The repaired project must build and work when this checkout is copied to another writable directory.\n')
    write(work/'task.toml',TOML.replace('software-engineering','debugging').replace('memory_mb = 2048','memory_mb = 3072'))
    files=[p for p in work.rglob('*') if p.is_file()]
    if len(files)>200 or sum(p.stat().st_size for p in files)>5000000:raise ValueError('Task over size cap')
    if final.exists():os.rename(final,ROOT/'work'/(slug+f'-older-{time.time_ns()}'))
    shutil.copytree(work,destination/('.'+slug+'-packing'))
    os.rename(destination/('.'+slug+'-packing'),final)
def go(slug):
    try:
        build(slug);(ROOT/'progress'/(slug+'.error')).unlink(missing_ok=True)
        print(time.strftime('%H:%M:%S'),'OK',slug,flush=True)
    except Exception as e:
        (ROOT/'progress'/(slug+'.error')).write_text(traceback.format_exc()[-5500:])
        print(time.strftime('%H:%M:%S'),'ERR',slug,str(e)[-170:].replace('\n',' '),flush=True)
if __name__=='__main__':
    seen={}
    with F.ThreadPoolExecutor(max_workers=7) as pool:
        while True:
            jobs=[]
            for p in sorted((ROOT/'rawrepo').glob('*.txt')):
                if (OUTPUT/p.stem).is_dir() or seen.get(p)==p.stat().st_mtime_ns:continue
                seen[p]=p.stat().st_mtime_ns;jobs.append(pool.submit(go,p.stem))
            for f in F.as_completed(jobs):f.result()
            time.sleep(2)
