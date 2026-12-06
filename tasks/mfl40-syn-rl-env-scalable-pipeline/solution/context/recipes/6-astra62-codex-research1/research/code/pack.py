import os, tempfile, shutil, concurrent.futures as F, json, subprocess, sys, time, traceback, re, hashlib, argparse
from pathlib import Path
from api import ROOT as R
from sections import parse
BASE='python:3.12-slim-bookworm'
TOML='''version = "1.0"

[metadata]
category = "software-engineering"
difficulty = "hard"

[agent]
timeout_sec = 10800

[verifier]
timeout_sec = 900

[environment]
build_timeout_sec = 900
cpus = 2
memory_mb = 4096
storage_mb = 4096
gpus = 0
'''
TEST='''#!/bin/sh
mkdir -p /logs/verifier
chmod 700 /tests /logs/verifier
if PYTHONDONTWRITEBYTECODE=1 python3 /tests/verify.py; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
'''
SQLIO="""Deliver a SQLite installation script at `/work/report.sql` for the schema in `/work/schema.sql`. It will be applied once with SQLite 3.40.1's executescript to an empty, freshly created schema, before loading each dataset. Use standard built-in SQLite SQL (including JSON1 and window functions); the installation may create helper views. It must expose a live view named `report` over the input tables, without external programs, extensions or user-defined functions.

The authoritative reporting policy is `report(db)` in the supplied `/work/model.py`. Its argument maps every input table name to its rows, each tuple in schema column order. The column names and column order of `SELECT * FROM report` must match `COLUMNS` in that file. The rows must equal the model's rows as a **multiset**: duplicate multiplicity and integer, text and NULL values matter; row order does not. In the worked example, `/work/example.json` lists the rows to insert per table (an omitted table is empty), and `/work/example-result.json` lists the resulting report rows."""
INVIO="""Install an executable command at `/usr/local/bin/__SLUG__`. There are no arguments. Read one UTF-8 JSON object from standard input with keys `context` and `observation`. Write one JSON value, the reconstructed source, to standard output and exit 0.

The supplied `/work/model.py` is the format specification. Given the input values c and o, **any** JSON source a for which `valid(c, a)` is true and `encode(c, a)` reproduces o is accepted. No original-source identity or tie-breaking is required. Every observation has at least one admissible source. The comparison ignores JSON whitespace and object key order; arrays retain order, and integer fields use JSON integers. The model is available to import or read. See `/work/example.json` and one compatible source in `/work/example-result.json`.

The command is run from an arbitrary working directory as an ordinary user, so install its supporting files in a readable location. It has 30 CPU seconds per input on a two-CPU container with 4 GiB RAM."""
PERFIO="""Install an executable command at `/usr/local/bin/__SLUG__`. With no arguments, read one UTF-8 JSON workload on stdin, write its JSON result on stdout and exit 0. `/work/model.py` contains the authoritative slow evaluator: return the value of `evaluate(workload)`, preserving array order, JSON types, and exact integer values. Whitespace and object key order do not matter. `/work/example.json` and `/work/example-result.json` are a worked input/output pair.

The command must process each workload, including at the scale described above, within **15 CPU seconds** on a two-CPU container with 4 GiB RAM. A direct evaluation of the old model can be useful for small cases. The command runs from an arbitrary working directory as an ordinary user; make it and its supporting files readable and executable as appropriate."""
def wr(p,s,m=None):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
    if m is not None:p.chmod(m)
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def build(slug,raw,dest=None):
    dest=dest or R/'candidates'/slug
    method=(R/'ideas'/slug).read_text().split('|',1)[0]
    sec=parse(raw)
    for n in ['CONTRACT','PROGRAM','SCENARIOS','TICKET']+(['SCHEMA'] if method=='sql' else []):
        if n not in sec:raise ValueError('missing '+n)
    for n in ['CONTRACT','SCENARIOS']+([] if method=='sql' else ['PROGRAM']): compile(sec[n],n,'exec')
    if any(x in sec['PROGRAM'] for x in ['FORGE_CODE_EOF','FORGE_ENTRY_EOF']):raise ValueError('delimiter in output')
    with tempfile.TemporaryDirectory(dir=R/'work',prefix=slug+'-') as tmp:
        t=Path(tmp);src=t/'src';src.mkdir();task=t/'folder'
        model=sec['CONTRACT']; fixtures=sec['SCENARIOS']; code=sec['PROGRAM']
        wr(src/'model.py',model);wr(src/'fixtures.py',fixtures)
        shutil.copy(R/'checklib.py',src/'checklib.py');shutil.copy(R/'capture_v2.py',src/'capture.py')
        if method=='sql':
            wr(src/'schema.sql',sec['SCHEMA']);wr(src/'answer.sql',code)
        else:wr(src/'answer.py',code)
        cmd=['docker','run','--rm','--network=none','--read-only','--memory=2g','--pids-limit=64','--cpus=2','--tmpfs','/tmp:rw,size=192m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=23','-e','METHOD='+method,'-v',str(src)+':/src:ro',BASE,'python3','/src/capture.py']
        p=subprocess.run(cmd,capture_output=True,timeout=100)
        if p.returncode!=0:raise ValueError('capture: '+p.stderr.decode(errors='replace')[-3000:])
        cap=json.loads(p.stdout); orig_example=cap.pop('example')
        env=task/'environment'; tests=task/'tests'; pub=env/'work'
        wr(pub/'model.py',model);wr(tests/'model.py',model)
        wr(tests/'fixtures.py',fixtures)
        wr(tests/'verify.py',(R/'verify_v2.py').read_text().replace('__METHOD__',method).replace('__SLUG__',slug))
        shutil.copy(R/'checklib.py',tests/'checklib.py');wr(tests/'test.sh',TEST,0o755)
        wr(pub/'example.json',json.dumps(orig_example['input'],ensure_ascii=False,indent=2)+'\n');wr(pub/'example-result.json',json.dumps(orig_example['answer'],ensure_ascii=False,indent=2)+'\n')
        if method=='sql':
            wr(pub/'schema.sql',sec['SCHEMA']);wr(tests/'schema.sql',sec['SCHEMA'])
            sol='#!/bin/sh\nset -eu\ncat > /work/report.sql <<\'FORGE_CODE_EOF\'\n'+code.rstrip()+'\nFORGE_CODE_EOF\n'
            io=SQLIO
        else:
            fn='solve(x["context"], x["observation"])' if method=='inverse' else 'solve(x)'
            sol=('#!/bin/sh\nset -eu\nmkdir -p /usr/local/lib/'+slug+'\ncat > /usr/local/lib/'+slug+'/impl.py <<\'FORGE_CODE_EOF\'\n'+code.rstrip()+
              '\nFORGE_CODE_EOF\ncat > /usr/local/bin/'+slug+' <<\'FORGE_ENTRY_EOF\'\n#!/usr/bin/env python3\nimport json, sys\nsys.path[:0] = ["/usr/local/lib/'+slug+'","/work"]\nfrom impl import solve\nx=json.load(sys.stdin)\njson.dump('+fn+',sys.stdout,allow_nan=False)\nprint()\nFORGE_ENTRY_EOF\nchmod 0755 /usr/local/bin/'+slug+'\n')
            io=INVIO if method=='inverse' else PERFIO
            if method=='perf':wr(tests/'scale-digests.json',json.dumps(cap.pop('gold'))+'\n')
        wr(task/'solution/solve.sh',sol,0o755);wr(env/'Dockerfile',f'FROM {BASE}\nWORKDIR /work\nCOPY work/ /work/\n')
        wr(task/'instruction.md',sec['TICKET'].strip()+'\n\n'+io.replace('__SLUG__',slug)+'\n')
        wr(task/'task.toml',TOML)
        files=list(task.rglob('*'));size=sum(p.stat().st_size for p in files if p.is_file())
        if len(files)>180 or size>4700000:raise ValueError('folder exceeds cap')
        if dest.exists():raise RuntimeError('destination already exists')
        task.rename(dest)
        cap.update(method=method,rawhash=h(raw),size=size);return cap
def one(p):
    slug=p.stem;raw=p.read_text()
    try:
        cap=build(slug,raw)
        wr(R/'meta'/f'{slug}.json',json.dumps(cap))
        (R/'progress'/f'{slug}.err').unlink(missing_ok=True)
        print('PACK',slug,cap,flush=True)
    except Exception as e:
        wr(R/'progress'/f'{slug}.err',traceback.format_exc()[-5200:])
        print('FAIL',slug,str(e)[-240:].replace('\n',' '),flush=True)
def main():
    inprog=set()
    with F.ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 14) as x:
        while True:
            for p in (R/'raw').glob('*.txt'):
                if (R/'candidates'/p.stem).exists() or (R/'progress'/(p.stem+'.err')).exists() or p in inprog:continue
                inprog.add(p);x.submit(one,p)
            time.sleep(1)
if __name__=='__main__':main()
