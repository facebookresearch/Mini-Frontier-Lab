import concurrent.futures as F,json,os,shutil,subprocess,time,traceback
from package import ROOT,OUTPUT,TOML,TESTSH,write
from sections import parse
from base import recipe,ensure
def build(slug,overwrite=False,*,data=None,destination=OUTPUT,workspace=None):
    final=destination/slug
    if final.is_dir() and not overwrite:return
    if data is None:data=(ROOT/'rawplan'/(slug+'.txt')).read_text()
    parts=parse(data)
    if missing:={'TICKET','PROGRAM','CONTRACT','SCENARIOS'}-set(parts):raise ValueError(f"Missing sections {missing}")
    w=(workspace or ROOT/'work')/slug
    if w.exists():shutil.rmtree(w)
    tests=w/'tests';sol=w/'solution';env=w/'environment'
    src=parts['PROGRAM']
    if not src.startswith('#!'):src='#!/usr/bin/env python3\n'+src
    compile(src,'planner','exec');compile(parts['CONTRACT'],'contract.py','exec');compile(parts['SCENARIOS'],'cases.py','exec')
    write(sol/slug,src,0o755);write(tests/'contract.py',parts['CONTRACT']);write(env/'work/contract.py',parts['CONTRACT'])
    write(tests/'cases.py',parts['SCENARIOS']);write(tests/'verify.py',(ROOT/'plan_driver.tpl').read_text().replace('__COMMAND__',slug))
    write(sol/'solve.sh',f'#!/bin/sh\nset -eu\ninstall -m 0755 /solution/{slug} /usr/local/bin/{slug}\n',0o755)
    profile=(ROOT/'profiles'/slug).read_text().strip()
    img=ensure(profile)
    cmd=['docker','run','--rm','--network=none','--read-only','--memory=2g','--cpus=2','--pids-limit=180','--tmpfs','/tmp:rw,exec,mode=1777,size=500m',
         '-v',f'{tests}:/tests:ro','-v',f'{env}/work:/work:ro','-v',f'{sol/slug}:/usr/local/bin/{slug}:ro','-v',f'{ROOT}/plan_capture.py:/capture.py:ro',
         '-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',img,'python3','/capture.py']
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=240)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-4000:] or f"capture exit {p.returncode}")
    found=json.loads(p.stdout);demo=found['demo']
    write(tests/'objectives.json',json.dumps(found['objectives'],indent=1)+'\n')
    write(env/'work/example.json',json.dumps(demo['instance'],indent=2)+'\n')
    write(env/'work/example-plan.json',json.dumps(demo['plan'],indent=2)+'\n')
    write(tests/'test.sh',TESTSH,0o755);write(env/'Dockerfile',recipe(profile)+'WORKDIR /work\nCOPY work/ /work/\n')
    ticket=parts['TICKET'].rstrip().replace('/usr/local/bin/SLUG','/usr/local/bin/'+slug)
    if '/usr/local/bin/'+slug not in ticket:ticket=f'Install the planner at `/usr/local/bin/{slug}`.\n\n'+ticket
    write(w/'instruction.md',ticket+'\n\nThe supplied `/work/example.json` and `/work/example-plan.json` give a worked instance and one optimal response. The planner runs as an ordinary user.\n')
    write(w/'task.toml',TOML.replace('software-engineering','optimization'))
    files=[p for p in w.rglob('*') if p.is_file()]
    if len(files)>200 or sum(p.stat().st_size for p in files)>5000000:raise ValueError("Over task limits")
    if final.exists():os.rename(final,ROOT/'work'/(slug+f'-older-{time.time_ns()}'))
    shutil.copytree(w,destination/('.'+slug+'-packing'));os.rename(destination/('.'+slug+'-packing'),final)
def go(slug):
    try:
        build(slug);(ROOT/'progress'/(slug+'.error')).unlink(missing_ok=True)
        print(time.strftime('%H:%M:%S'),'OK',slug,flush=True)
    except Exception as exc:
        (ROOT/'progress'/(slug+'.error')).write_text(traceback.format_exc()[-5000:])
        print(time.strftime('%H:%M:%S'),'ERR',slug,str(exc)[-150:].replace('\n',' '),flush=True)
if __name__=='__main__':
    seen={}
    with F.ThreadPoolExecutor(max_workers=8) as pool:
        while True:
            jobs=[]
            for p in sorted((ROOT/'rawplan').glob('*.txt')):
                if (OUTPUT/p.stem).exists() or seen.get(p)==p.stat().st_mtime_ns:continue
                seen[p]=p.stat().st_mtime_ns;jobs.append(pool.submit(go,p.stem))
            for f in F.as_completed(jobs):f.result()
            time.sleep(2)
