import argparse, base64, concurrent.futures as F, gzip, json, os, re, shlex, shutil, subprocess, sys, time, traceback
from pathlib import Path
from api import ROOT
OUTPUT=ROOT/'candidates'
TESTSH='''#!/bin/sh
set -eu
mkdir -p /logs/verifier
chmod 700 /tests /logs/verifier
if PYTHONHASHSEED=0 python3 -B /tests/verify.py; then
    result=1
else
    result=0
fi
printf '%s\\n' "$result" > /logs/verifier/reward.txt
'''
TOML='''version = "1.0"

[metadata]
difficulty = "hard"
category = "software-engineering"

[agent]
timeout_sec = 14400

[verifier]
timeout_sec = 900

[environment]
build_timeout_sec = 600
cpus = 2
memory_mb = 2048
storage_mb = 2048
gpus = 0
'''
from sections import parse, body as cleanpart
def parts(data):
    result=parse(data)
    missing={'TICKET','PROGRAM','SCENARIOS'}-set(result)
    if missing:raise ValueError(f'Missing {sorted(missing)} sections')
    return result
def write(p,s,mode=None):
    p.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(s,bytes):p.write_bytes(s)
    else:p.write_text(s)
    if mode:p.chmod(mode)
def safepath(root, name):
    p=Path(name)
    if p.is_absolute() or '..' in p.parts or not p.parts:raise ValueError(f"bad example path {name}")
    return root/p
def make_example(folder, slug, demo, outs):
    (folder/'example').mkdir(parents=True)
    for name,payload in demo['files'].items():
        write(safepath(folder/'example',name),base64.b64decode(payload))
    doc=["# Worked example","", "Make a working copy of the example input and run the following commands.","", "```sh",
         "scratch=$(mktemp -d)", 'cp -R /work/example/. "$scratch/"', 'cd "$scratch"']
    for i,s in enumerate(demo["steps"]):
        stdin=base64.b64decode(s["stdin"])
        redir=""
        if stdin:
            name=f"example-stdin-{i+1}"
            write(folder/name,stdin)
            redir=f" < /work/{name}"
        doc.append(shlex.join([f"/usr/local/bin/{slug}",*s.get("args",[])])+redir)
    doc.extend(["```",""])
    for i,(s,out) in enumerate(zip(demo["steps"],outs),1):
        doc.extend([f"## Invocation {i}","",f"Expected exit status {s.get('rc',0)}.",""])
        for name,val in out.items():
            fmt=s.get("out","json") if name=="stdout" else s.get("check",{})[name]
            label="Standard output" if name=="stdout" else f"File `{name}`"
            if fmt=="absent":
                doc.extend([label+" should be absent.",""])
            elif fmt=="bytes":
                doc.extend([f"{label} consists of {val['size']} bytes with SHA-256 `{val['sha256']}`.",""])
            else:
                body=(val if fmt=="text" else "\n".join(json.dumps(v,ensure_ascii=False) for v in val) if fmt=="jsonl" else
                      json.dumps(val,ensure_ascii=False,indent=2))
                if len(body)>6000:
                    body=body[:1600]+"\n[output preview truncated]"
                # Some text formats legitimately contain characters unavailable in UTF-8, e.g. lone surrogate units.
                body=body.encode("utf-8","backslashreplace").decode()
                doc.extend([label,"", "```",body,"```",""])
    write(folder/"EXAMPLE.md","\n".join(doc)+"\n")
def build(slug,overwrite=False,*,data=None,destination=OUTPUT,workspace=None,extra=None):
    final=destination/slug
    if final.is_dir() and not overwrite:return True
    data=(ROOT/'raw2'/f'{slug}.txt').read_text()
    sec=parts(data)
    sec['TICKET']=sec['TICKET'].replace('/usr/local/bin/SLUG','/usr/local/bin/'+slug)
    for char in ('‑','–','−','‐'):
        sec['TICKET']=sec['TICKET'].replace(slug.replace('-',char),slug)
    if f'/usr/local/bin/{slug}' not in sec['TICKET'] :
        sec['TICKET']=f'Install the command at `/usr/local/bin/{slug}`.\n\n'+sec['TICKET']
    if f"/usr/local/bin/{slug}" not in sec['TICKET']:
        raise ValueError("Ticket does not specify executable path")
    if not sec["PROGRAM"].startswith("#!"):
        sec["PROGRAM"]="#!/usr/bin/env python3\n"+sec["PROGRAM"]
    compile(sec["PROGRAM"],slug,"exec");compile(sec["SCENARIOS"],"cases.py","exec")
    work=(workspace or ROOT/'work')/slug
    if work.exists():shutil.rmtree(work)
    tests=work/"tests";solution=work/"solution";env=work/"environment"
    tests.mkdir(parents=True,mode=0o700)
    write(tests/'cases.py',sec['SCENARIOS'])
    driver=(ROOT/'driver.tpl').read_text().replace('__TASK_COMMAND__',slug)
    if extra=='perf':
        driver=driver.replace('COMMAND_TIMEOUT = 120','COMMAND_TIMEOUT = 25')
    write(tests/'verify.py',driver)
    if extra:
        companion='baseline.py' if extra=='perf' else 'legacy_codec.py'
        code=sec['BASELINE' if extra=='perf' else 'COMPANION']
        if not code.startswith('#!'):code='#!/usr/bin/env python3\n'+code
        compile(code,companion,"exec")
        write(env/'work'/companion,code,0o755)
        if extra=='source':write(tests/'fixture_writer.py',code)

    write(solution/slug,sec['PROGRAM'],0o755)
    write(solution/'solve.sh',f'#!/bin/sh\nset -eu\ninstall -m 0755 /solution/{slug} /usr/local/bin/{slug}\n',0o755)
    cmd=['docker','run','--rm','--network=none','--read-only','--memory=950m','--pids-limit=80','--cpus=1.5','--tmpfs','/tmp:rw,exec,mode=1777,size=300m',
         '-v',f'{tests}:/tests:ro','-v',f'{solution/slug}:/usr/local/bin/{slug}:ro','-v',f'{ROOT}/capture.py:/capture.py:ro',
         '-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','python:3.12-slim-bookworm','python3','/capture.py']
    if extra:
        cmd[cmd.index(f'{ROOT}/capture.py:/capture.py:ro')]=f'{ROOT}/capture_extra.py:/capture.py:ro'
        cmd[cmd.index('--memory=950m')]='--memory=2048m'
        cmd[cmd.index('--cpus=1.5')]='--cpus=2'
        cmd[cmd.index('python:3.12-slim-bookworm'):cmd.index('python:3.12-slim-bookworm')]=['-v',f'{env}/work:/work:ro','-e',f'TASK_FAMILY={extra}']
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=200 if extra else 160)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-3000:] or f"capture exit {p.returncode}")
    try:
        cap=json.loads(p.stdout)
    except Exception as e:
        raise ValueError(f"capture output invalid: {e} .. {p.stdout[:300]}") from e
    gold=json.dumps(cap['expected'],ensure_ascii=True,indent=1,allow_nan=False).encode()+b'\n'
    if len(gold)>180000:
        write(tests/'expected.json.gz',gzip.compress(gold,mtime=0))
    else:write(tests/'expected.json',gold)
    make_example(env/'work',slug,cap['demo'],cap['expected'][0])
    write(tests/'test.sh',TESTSH,0o755)
    write(env/'Dockerfile','FROM python:3.12-slim-bookworm\nWORKDIR /work\nCOPY work/ /work/\n')
    write(work/'instruction.md',sec['TICKET'].rstrip()+"\n\nA worked invocation and its input files are available in `/work/EXAMPLE.md` and `/work/example/`. The installed command must be runnable by an ordinary user from a working directory containing the supplied inputs.\n")
    write(work/'task.toml',TOML)
    allfiles=[path for path in work.rglob('*') if path.is_file()]
    size=sum(path.stat().st_size for path in allfiles)
    if size>5000000 or len(allfiles)>200:raise ValueError(f"size cap {size} bytes, {len(allfiles)} files")
    if final.exists():
        os.rename(final,ROOT/'work'/(slug+f'-older-{time.time_ns()}'))
    shutil.copytree(work,destination/('.'+slug+'-packing'))
    os.rename(destination/('.'+slug+'-packing'),final)
    return True
def process_slug(slug,overwrite=False):
    try:
        build(slug,overwrite)
        (ROOT/'progress'/(slug+'.error')).unlink(missing_ok=True)
        print(time.strftime('%H:%M:%S'),"OK",slug,flush=True)
    except Exception as e:
        (ROOT/'progress'/(slug+'.error')).write_text(traceback.format_exc()[-4500:])
        print(time.strftime('%H:%M:%S'),"ERR",slug,str(e)[-240:].replace('\n',' '),flush=True)
def run():
    P=argparse.ArgumentParser()
    P.add_argument("--watch",action="store_true");P.add_argument("--overwrite",action="store_true");P.add_argument("-j",type=int,default=8);P.add_argument("slugs",nargs='*')
    a=P.parse_args()
    seen={}
    with F.ThreadPoolExecutor(max_workers=a.j) as pool:
        while True:
            jobs=[]
            for p in sorted((ROOT/'raw2').glob('*.txt')):
                if a.slugs and p.stem not in a.slugs:continue
                if (OUTPUT/p.stem).exists() and not a.overwrite:continue
                if seen.get(p)==p.stat().st_mtime_ns:continue
                seen[p]=p.stat().st_mtime_ns
                jobs.append(pool.submit(process_slug,p.stem,a.overwrite))
            for f in F.as_completed(jobs):f.result()
            if not a.watch:break
            time.sleep(2)
if __name__=="__main__":run()
