from pathlib import Path
import concurrent.futures as F, gzip, json, os, re, shlex, shutil, subprocess, sys, time, traceback
from package import ROOT,OUTPUT,TOML,TESTSH,cleanpart,write
def build(slug,overwrite=False,*,data=None,destination=OUTPUT,workspace=None):
    if data is None:data=(ROOT/'rawsql'/(slug+'.txt')).read_text()
    from sections import parse
    sec=parse(data)
    if 'TICKET' in sec:sec['TICKET']=sec['TICKET'].replace('/work/SLUG.sql','/work/'+slug+'.sql')
    if missing:={"TICKET","SCHEMA","PROGRAM","SCENARIOS"}-set(sec):
        raise ValueError(f"Missing SQL task sections {sorted(missing)}")
    for char in ('‑','–','−','‐'):
        sec['TICKET']=sec['TICKET'].replace(slug.replace('-',char),slug)
    if '/work/'+slug+'.sql' not in sec['TICKET']:
        sec['TICKET']=f'Write the migration or extension script to `/work/{slug}.sql`.\n\n'+sec['TICKET']
    work=(workspace or ROOT/'work')/slug
    if work.exists():shutil.rmtree(work)
    tests=work/"tests";solution=work/"solution";env=work/"environment"
    write(tests/'schema.sql',sec['SCHEMA']);write(env/'work/schema.sql',sec['SCHEMA'])
    compile(sec['SCENARIOS'],'cases.py','exec')
    write(tests/'cases.py',sec['SCENARIOS'])
    write(tests/'verify.py',(ROOT/'sql_driver.tpl').read_text().replace('__SLUG__',slug))
    write(solution/(slug+'.sql'),sec['PROGRAM'])
    write(solution/'solve.sh',f'#!/bin/sh\nset -eu\ninstall -m 0644 /solution/{slug}.sql /work/{slug}.sql\n',0o755)
    cmd=['docker','run','--rm','--network=none','--read-only','--memory=950m','--cpus=1.5','--pids-limit=80','--tmpfs','/tmp:size=256m',
         '-v',f'{tests}:/tests:ro','-v',f'{solution}:/work:ro','-v',f'{ROOT}/sql_capture.py:/capture.py:ro',
         '-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','python:3.12-slim-bookworm','python3','/capture.py']
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=160)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-3000:] or f"capture exit {p.returncode}")
    cap=json.loads(p.stdout)
    gold=json.dumps(cap['expected'],indent=1,allow_nan=False).encode()+b'\n'
    if len(gold)>180000:write(tests/'expected.json.gz',gzip.compress(gold,mtime=0))
    else:write(tests/'expected.json',gold)
    write(tests/'test.sh',TESTSH,0o755)
    write(env/'Dockerfile','FROM python:3.12-slim-bookworm\nWORKDIR /work\nCOPY work/ /work/\n')
    write(env/'work/example.json',json.dumps(cap['demo'],indent=2)+'\n')
    write(env/'work/example-rows.json',json.dumps(cap['expected'][0],indent=2)+'\n')
    write(work/'instruction.md',sec['TICKET'].rstrip()+'\n\nThe application enables `PRAGMA foreign_keys=ON` and `PRAGMA recursive_triggers=ON`. The initial schema is `/work/schema.sql`. In the worked case `/work/example.json`, `setup` statements precede installation and `steps` follow it in order, on the same connection. The result rows for its queries appear in `/work/example-rows.json`.\n')
    write(work/'task.toml',TOML.replace('software-engineering','data-engineering'))
    files=[p for p in work.rglob('*') if p.is_file()]
    if len(files)>200 or sum(p.stat().st_size for p in files)>5000000:raise ValueError('Task over size cap')
    final=destination/slug
    if final.exists():
        if not overwrite:return
        os.rename(final,ROOT/'work'/(slug+f'-older-{time.time_ns()}'))
    shutil.copytree(work,destination/('.'+slug+'-packing'))
    os.rename(destination/('.'+slug+'-packing'),final)
def go(slug):
    try:
        build(slug)
        (ROOT/'progress'/(slug+'.error')).unlink(missing_ok=True)
        print(time.strftime('%H:%M:%S'),'OK',slug,flush=True)
    except Exception as exc:
        (ROOT/'progress'/(slug+'.error')).write_text(traceback.format_exc()[-4500:])
        print(time.strftime('%H:%M:%S'),'ERR',slug,str(exc)[-150:].replace('\n',' '),flush=True)
if __name__=='__main__':
    seen={}
    with F.ThreadPoolExecutor(max_workers=6) as pool:
        while True:
            jobs=[]
            for path in sorted((ROOT/'rawsql').glob('*.txt')):
                if (OUTPUT/path.stem).exists() or seen.get(path)==path.stat().st_mtime_ns:continue
                seen[path]=path.stat().st_mtime_ns
                jobs.append(pool.submit(go,path.stem))
            for f in F.as_completed(jobs):f.result()
            time.sleep(3)
