import argparse, base64, concurrent.futures as F, gzip, json, os, re, shlex, shutil, subprocess, sys, time, traceback, hashlib
from pathlib import Path
from api import ROOT
from sections import parse
OUTPUT=ROOT/'candidates'
TESTSH='''#!/bin/bash
# Runs the black-box fixture cases in /tests/cases.py against the installed command and compares every
# observable result with /tests/expected.json (captured from the reference implementation).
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
timeout_sec = 7200

[verifier]
timeout_sec = 1200

[environment]
build_timeout_sec = 600
cpus = 2
memory_mb = 4096
storage_mb = 4096
gpus = 0
'''
ACCEPT='''

## Worked example and acceptance

A worked invocation with its input files and the exact expected results is provided in `/work/EXAMPLE.md` and `/work/example/`.

The command is exercised black-box: each check creates a fresh working directory containing only that check's input files, runs `/usr/local/bin/{slug}` there as an unprivileged user (so the installed file must be readable and executable by every user) with the arguments described above, and compares the exit status, standard output and the output files named above with the behaviour specified in this document. JSON output is compared by value (object key order and whitespace are irrelevant, array order matters, integers must be printed as integers, non-integer numbers are compared with a tolerance of 1e-9 (relative or absolute)), text output is compared exactly apart from trailing newlines, and binary output files byte for byte. Standard error is never compared. Every invocation must finish within {limit} seconds. Python 3.12 (standard library only) is available in the image.
'''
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
                    body=body[:2400]+"\n[output preview truncated]"
                body=body.encode("utf-8","backslashreplace").decode()
                doc.extend([label+(" (JSON value)" if fmt=="json" else " (one JSON value per line)" if fmt=="jsonl" else " (text)"),"", "```",body,"```",""])
    write(folder/"EXAMPLE.md","\n".join(doc)+"\n")
def solve_sh(slug,program):
    assert "RSI_PROGRAM_EOF" not in program
    return ("#!/bin/bash\n# Reference solution: installs the reference implementation (a real program that computes every result from its inputs).\nset -euo pipefail\n"
            f"cat > /usr/local/bin/{slug} <<'RSI_PROGRAM_EOF'\n"+program.rstrip("\n")+"\nRSI_PROGRAM_EOF\n"+f"chmod 0755 /usr/local/bin/{slug}\n")
def run_capture(tests,progfile,slug,extra=None,env=None,timeout=240):
    cmd=['docker','run','--rm','--network=none','--read-only','--memory=2g','--pids-limit=256','--cpus=2','--tmpfs','/tmp:rw,exec,mode=1777,size=600m',
         '-v',f'{tests}:/tests:ro','-v',f'{progfile}:/usr/local/bin/{slug}:ro','-v',f'{ROOT}/{"capture_extra.py" if extra else "capture.py"}:/capture.py:ro',
         '-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1']
    if extra: cmd+=['-v',f'{env}/work:/work:ro','-e',f'TASK_FAMILY={extra}']
    cmd+=['python:3.12-slim-bookworm','python3','/capture.py']
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-3000:] or f"capture exit {p.returncode}")
    try: return json.loads(p.stdout)
    except Exception as e: raise ValueError(f"capture output invalid: {e} .. {p.stdout[:300]}") from e
def build(slug,overwrite=False,*,data=None,destination=OUTPUT,rawdir='raw'):
    final=destination/slug
    if final.is_dir() and not overwrite:return True
    if data is None: data=(ROOT/rawdir/f'{slug}.txt').read_text()
    sec=parse(data,first='BASELINE' if 'perf' in str(rawdir) else None)
    missing={'TICKET','PROGRAM','SCENARIOS'}-set(sec)
    if missing:raise ValueError(f'Missing {sorted(missing)} sections')
    if 'perf' in str(rawdir) and 'BASELINE' not in sec: raise ValueError("Missing ['BASELINE'] sections")
    extra='perf' if 'BASELINE' in sec else 'source' if 'COMPANION' in sec else None
    sec['TICKET']=sec['TICKET'].replace('/usr/local/bin/SLUG','/usr/local/bin/'+slug)
    for char in ('‑','–','−','‐'):
        sec['TICKET']=sec['TICKET'].replace(slug.replace('-',char),slug)
    if f'/usr/local/bin/{slug}' not in sec['TICKET'] :
        sec['TICKET']=f'Install the command at `/usr/local/bin/{slug}`.\n\n'+sec['TICKET']
    if not sec["PROGRAM"].startswith("#!"):
        sec["PROGRAM"]="#!/usr/bin/env python3\n"+sec["PROGRAM"]
    compile(sec["PROGRAM"],slug,"exec");compile(sec["SCENARIOS"],"cases.py","exec")
    if len(sec['TICKET'])<1200: raise ValueError("ticket too short")
    work=ROOT/'work'/slug
    if work.exists():shutil.rmtree(work)
    tests=work/"tests";solution=work/"solution";env=work/"environment"
    tests.mkdir(parents=True,mode=0o755)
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
    progfile=ROOT/'work'/(slug+'.prog'); write(progfile,sec['PROGRAM'],0o755)
    write(solution/'solve.sh',solve_sh(slug,sec['PROGRAM']),0o755)
    cap=run_capture(tests,progfile,slug,extra,env,timeout=600 if extra else 240)
    gold=json.dumps(cap['expected'],ensure_ascii=True,indent=1,allow_nan=False).encode()+b'\n'
    if len(gold)>400000:
        write(tests/'expected.json.gz',gzip.compress(gold,mtime=0))
    else:write(tests/'expected.json',gold)
    make_example(env/'work',slug,cap['demo'],cap['expected'][0])
    write(tests/'test.sh',TESTSH,0o755)
    write(env/'Dockerfile','FROM python:3.12-slim-bookworm\nWORKDIR /work\nCOPY work/ /work/\n')
    write(work/'instruction.md',sec['TICKET'].rstrip()+ACCEPT.replace('{slug}',slug).replace('{limit}','25' if extra=='perf' else '120'))
    write(work/'task.toml',TOML)
    write(ROOT/'meta'/(slug+'.json'),json.dumps(dict(slug=slug,extra=extra,method=rawdir,ncases=len(cap['expected']),time=time.time())))
    allfiles=[path for path in work.rglob('*') if path.is_file()]
    size=sum(path.stat().st_size for path in allfiles)
    if size>4500000 or len(allfiles)>150:raise ValueError(f"size cap {size} bytes, {len(allfiles)} files")
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(work,destination/('.'+slug+'-packing'))
    os.rename(destination/('.'+slug+'-packing'),final)
    return True
def process_slug(slug,overwrite=False,rawdir='raw'):
    try:
        build(slug,overwrite,rawdir=rawdir)
        (ROOT/'progress'/(slug+'.error')).unlink(missing_ok=True)
        print(time.strftime('%H:%M:%S'),"OK",slug,flush=True)
    except Exception as e:
        (ROOT/'progress'/(slug+'.error')).write_text(traceback.format_exc()[-4500:])
        print(time.strftime('%H:%M:%S'),"ERR",slug,str(e)[-240:].replace('\n',' '),flush=True)
def run():
    P=argparse.ArgumentParser()
    P.add_argument("--watch",action="store_true");P.add_argument("--overwrite",action="store_true");P.add_argument("-j",type=int,default=24);P.add_argument("--raw",default="raw");P.add_argument("slugs",nargs='*')
    a=P.parse_args()
    seen={}
    (ROOT/'meta').mkdir(exist_ok=True)
    with F.ThreadPoolExecutor(max_workers=a.j) as pool:
        while True:
            jobs=[]
            for p in sorted((ROOT/a.raw).glob('*.txt')):
                if a.slugs and p.stem not in a.slugs:continue
                if (OUTPUT/p.stem).exists() and not a.overwrite:continue
                if seen.get(p)==p.stat().st_mtime_ns:continue
                seen[p]=p.stat().st_mtime_ns
                jobs.append(pool.submit(process_slug,p.stem,a.overwrite,a.raw))
            for f in F.as_completed(jobs):f.result()
            if not a.watch:break
            time.sleep(2)
if __name__=="__main__":run()
