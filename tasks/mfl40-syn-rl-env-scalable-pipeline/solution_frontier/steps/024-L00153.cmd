cat > /tmp/lab/verify.tpl <<'PY'
"""Black-box verification against the shipped specification, with private input seeds."""
import collections, gzip, hashlib, json, os, random, resource, signal, sqlite3, subprocess, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'spec'))
import semantics, profiles

FAMILY = '__FAMILY__'
SEEDS = __SEEDS__
STAGES = __STAGES__
SCHEMA = (ROOT/'spec/schema.sql').read_text() if FAMILY == 'sql' else None
ANSWER = Path('/work') / {'sql':'report.sql','inv':'recover.py','codec':'decode.py','fast':'compute.py'}[FAMILY]
BUDGET = 12 if FAMILY == 'fast' else 60
def canon(x):
    return json.dumps(x, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False)
def json_form(v):
    return json.loads(canon(v))
def digest(v):
    return hashlib.sha256(canon(v).encode()).hexdigest()
def within_budget():
    resource.setrlimit(resource.RLIMIT_CPU, (BUDGET, BUDGET + 1))
def run_file(payload):
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d, 0o755)
        inp = Path(d) / ('capture.bin' if FAMILY=='codec' else 'input.json')
        inp.write_bytes(payload); inp.chmod(0o644)
        cp = subprocess.run([sys.executable, str(ANSWER), str(inp)], cwd=d, user=65534, group=65534, extra_groups=(),
                            preexec_fn=within_budget, timeout=150, capture_output=True,
                            env={'PATH':'/usr/local/bin:/usr/bin:/bin','LC_ALL':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1','HOME':'/tmp'})
        if cp.returncode:
            raise RuntimeError(f'{ANSWER.name} exited {cp.returncode}: {cp.stderr[-500:].decode(errors="replace")}')
        result = json.loads(cp.stdout)
        canon(result)  # require a finite JSON value
        return result
def db_input(job):
    db = sqlite3.connect(':memory:')
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    for table, rows in job.items():
        if rows:
            quoted='"'+table.replace('"','""')+'"'
            db.executemany('INSERT INTO '+quoted+' VALUES ('+','.join('?' for _ in rows[0])+')', rows)
    db.commit()
    db.execute('PRAGMA query_only=ON')
    return db
def bag(values):
    return collections.Counter(tuple(r) for r in values)
def one(seed, scale, *, capture, gold):
    global example, baseline_max
    job = json_form(profiles.make(seed, scale))
    if FAMILY=='sql':
        db = db_input(job)
        expected = list(semantics.report(db))
        t = time.process_time()
        db.set_progress_handler(lambda: int(time.process_time() - t > BUDGET), 10000)
        actual = list(db.execute(ANSWER.read_text()))
        if bag(actual) != bag(expected):
            raise ValueError(f'report mismatch: actual {str(actual)[:700]}, expected {str(expected)[:700]}')
        db.close()
        signature = digest(sorted(map(canon,expected)))
        if capture and example is None: example=(job,expected)
    elif FAMILY=='inv':
        actual = run_file(canon(job).encode())
        if not semantics.accept(job, actual):
            raise ValueError('reconstruction does not satisfy semantics.accept for this job')
        signature=digest(job)
        if capture and example is None: example=(job,actual)
    elif FAMILY=='codec':
        if not semantics.valid(job): raise ValueError('profile violates logical data model')
        payload = bytes(semantics.encode(job))
        actual = run_file(payload)
        if not semantics.valid(actual) or bytes(semantics.encode(actual)) != payload:
            raise ValueError('decoded object is not valid or does not reproduce the supplied bytes')
        signature=hashlib.sha256(payload).hexdigest()
        if capture and example is None: example=(payload,actual)
    else:
        payload=canon(job).encode()
        actual=run_file(payload)
        if scale <= 2:
            t=time.process_time()
            expected=semantics.evaluate(job)
            baseline_max=max(baseline_max,time.process_time()-t)
            if canon(actual) != canon(expected):
                raise ValueError(f'disagreement with direct semantics: got {str(actual)[:500]}, expected {str(expected)[:500]}')
        elif not capture and digest(actual)!=gold[str(seed)+':'+str(scale)]:
            raise ValueError('incorrect result for full-size job')
        elif capture: gold[str(seed)+':'+str(scale)]=digest(actual)
        signature=digest(actual)
        if capture and example is None: example=(job,actual)
    return signature
def main(capture=False):
    global baseline_max,example
    example=None;baseline_max=0
    gold={} if capture or FAMILY!='fast' else json.loads((ROOT/'expected-digests.json').read_text())
    distinct=set()
    for i,(seed,scale) in enumerate(zip(SEEDS,STAGES)):
        try:
            distinct.add(one(seed,scale,capture=capture,gold=gold))
        except Exception as exc: raise RuntimeError(f'case {i+1} (seed={seed}, scale={scale}) failed') from exc
    if capture:
        folder=Path('/capture')
        x,y=example
        if FAMILY=='codec': (folder/'example.bin').write_bytes(x)
        else: (folder/'example.json').write_text(json.dumps(x,indent=1,ensure_ascii=True)+'\n')
        (folder/'example-result.json').write_text(json.dumps(y,indent=1,ensure_ascii=True)+'\n')
        (folder/'gold.json').write_text(json.dumps(gold,sort_keys=True))
        (folder/'diversity.json').write_text(json.dumps({'distinct':len(distinct),'small_slow_seconds':baseline_max}))
    print(f'{len(SEEDS)} inputs passed')
if __name__=='__main__': main()
PY
cat > /tmp/lab/pack.py <<'PY'
from pathlib import Path
import json,re,os,sys,time,hashlib,traceback,shutil,subprocess,tempfile,random,math
from concurrent.futures import ThreadPoolExecutor
from sections import body
R=Path('/tmp/lab')
BASE='python:3.12-slim-bookworm'
def sections(s):
 marks=list(re.finditer(r'^\s*===\s*(OVERVIEW|SCHEMA|CONTRACT|PROGRAM|PROFILE|END)\s*===\s*$',s,re.M))
 return {m[1]:body(s[m.end():marks[i+1].start() if i+1<len(marks) else None]) for i,m in enumerate(marks)}
def write(p,s,mode=0o644):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s);p.chmod(mode)
def dg(tree):
 h=hashlib.sha256()
 for p in sorted(tree.rglob('*')):
  if p.is_file():h.update(str(p.relative_to(tree)).encode()+b'\0'+hashlib.sha256(p.read_bytes()).digest())
 return h.hexdigest()
TEST="""#!/bin/bash
set -u
mkdir -p /logs/verifier
chmod 700 /tests /logs/verifier
if PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -B /tests/verify.py; then
  score=1
else
  score=0
fi
echo "$score" > /logs/verifier/reward.txt
"""
TOML="""version = "1.0"

[metadata]
category = "__CATEGORY__"
difficulty = "hard"

[agent]
timeout_sec = 14400

[verifier]
timeout_sec = 2400

[environment]
build_timeout_sec = 300
cpus = 2
memory_mb = 4096
storage_mb = 4096
gpus = 0
"""
DOC={
'sql':"""Write **/work/report.sql**, a single parameter-free read-only SQLite query. The client loads the DDL in `/work/schema.sql` into an empty SQLite 3.40.1 database with foreign keys enabled and inserts the input rows (table names mapped to lists of rows in column declaration order). It then evaluates your query once using Python's `sqlite3.Connection.execute`, with query_only enabled. Use the built-in SQLite features available here; the database has no custom functions or extensions.

The authoritative definition of the report is the public Python function **report(db) in /work/semantics.py**. Return the same multiset of rows, comparing columns in positional order and preserving duplicates. Row order and column labels do not matter. The input profiles are given by `make(seed, scale)` in `/work/profiles.py`: support the cases it can generate for nonnegative 63-bit seeds and scale levels 1 through 4. The query receives only the populated relations. It has a budget of 60 CPU seconds per database. The example input tables are in `/work/example.json`; the corresponding output rows are in `/work/example-result.json`.""",
'inv':"""Implement **/work/recover.py**. The client runs `python3 /work/recover.py INPUT.json` and supplies the input by filename. On success, exit 0 and print a single JSON value to stdout. The exact definition of a correct reconstruction is **accept(job, answer) in /work/semantics.py**: the printed JSON value must satisfy that predicate for the parsed input. Any answer satisfying it is accepted; there is no preferred witness. You may use the supplied module.

The supported job profile is the output of `make(seed, scale)` in `/work/profiles.py`, read back as JSON. Support nonnegative 63-bit seeds and scale levels 1 through 4. No seed is passed to your program. A sample job and one valid answer are provided in `/work/example.json` and `/work/example-result.json`.""",
'codec':"""Implement **/work/decode.py**. The client runs `python3 /work/decode.py INPUT.bin`. Read the file as bytes, exit 0 and print one JSON value to stdout. The public writer in **/work/semantics.py** defines the wire format: on the parsed result `obj`, `valid(obj)` must hold and `bytes(encode(obj))` must equal the entire input byte for byte. Any logical object meeting those two conditions is acceptable, including when the representation admits equivalent preimages. You can import the writer module.

The input profile consists of the bytes written by `encode(obj)` for logical objects from `make(seed, scale)` in `/work/profiles.py` (converted to JSON values), for nonnegative 63-bit seeds and scale levels 1 through 4. Inputs are complete files from this writer; malformed input handling is not required. A sample capture and a corresponding decoded object are in `/work/example.bin` and `/work/example-result.json`.""",
'fast':"""Implement **/work/compute.py**, run as `python3 /work/compute.py INPUT.json`. Read the job from the given file, exit 0, and print one JSON value to stdout. For every supported job, produce exactly the JSON result of the public direct computation **evaluate(job) in /work/semantics.py**. Object key order and whitespace are immaterial; arrays retain their order and scalar types (including integer representation) are significant.

The supported workload is given by `make(seed, scale)` in `/work/profiles.py`, read back as JSON, for nonnegative 63-bit seeds and scale levels 1 through 4. The seed and level are not passed to the command. The computation must fit within **12 CPU seconds per invocation**, including on scale 4; the direct implementation is provided to explain the semantics and to check small inputs. You may import its helpers. A small input job and its result are in `/work/example.json` and `/work/example-result.json`."""
}
CLIENV="""\n\nThe command can be called by an ordinary user from a different working directory, with an absolute input path. Place any helpers it needs in readable locations. Python 3.12 and its standard library are installed. Each invocation has %s CPU seconds and a 150-second wall-clock limit. Only the exit status and JSON value on stdout are used. Treat the supplied semantics and input profiles as fixed specifications.\n"""
def script(fam,program):
 if fam=='sql':return program
 ext={"fast":("solve","json.loads(Path(sys.argv[1]).read_bytes())"),"inv":("solve","json.loads(Path(sys.argv[1]).read_bytes())"),"codec":("decode","Path(sys.argv[1]).read_bytes()")}[fam]
 return program.rstrip()+"\n\nif __name__ == '__main__':\n    import json, sys\n    from pathlib import Path\n    print(json.dumps("+ext[0]+"("+ext[1]+"), allow_nan=False))\n"
def pack(slug,path,tag=''):
 info=json.loads((R/'work'/f'{slug}.info').read_text());fam=info['fam']
 s=sections(path.read_text());assert {'CONTRACT','PROGRAM','OVERVIEW','PROFILE'}<=s.keys(),str(s.keys())
 answer={'sql':'report.sql','fast':'compute.py','inv':'recover.py','codec':'decode.py'}[fam]
 for k in ('PROFILE','CONTRACT')+(() if fam=='sql' else ('PROGRAM',)):
  compile(s[k],k,'exec')
 assert len(s['PROGRAM'])>280,'trivial program size'
 if fam!='sql':assert re.search(r'\bdef\s+'+('decode' if fam=='codec' else 'solve')+r'\s*\(',s['PROGRAM']), 'missing entry function'
 assert re.search(r'\bdef\s+make\s*\(',s['PROFILE']), 'missing profile function'
 assert not re.search(r'if\s+__name__\s*==',s['PROGRAM']) if fam!='sql' else True,'reference already has a CLI'
 seedbase=int.from_bytes(hashlib.blake2s(slug.encode()).digest()[:8],'little')
 rng=random.Random(seedbase)
 stages=[1,1,1,1,2,2,2,2,2,2,3,3,3,3,4,4,4,4] if fam!='fast' else [1,1,1,1,1,1,2,2,2,2,2,2,3,3,4,4]
 seeds=[rng.randrange(1<<62) for x in stages]
 with tempfile.TemporaryDirectory(dir=R/'tmp',prefix=slug+'-') as td:
  base=Path(td);d=base/'task';pub=d/'environment/work';test=d/'tests'
  spec=test/'spec';cap=base/'cap';cap.mkdir()
  for loc in (pub,spec):
   write(loc/'profiles.py',s['PROFILE']);write(loc/'semantics.py',s['CONTRACT'])
   if fam=='sql':write(loc/'schema.sql',s['SCHEMA'])
  program=script(fam,s['PROGRAM'])
  write(base/'answer',program)
  write(d/'solution/solve.sh',f"#!/bin/bash\nset -euo pipefail\ncat > /work/{answer} <<'REFERENCE_END'\n"+program.rstrip()+"\nREFERENCE_END\n"+f"chmod 0644 /work/{answer}\n",0o755)
  verify=(R/'verify.tpl').read_text().replace('__FAMILY__',fam).replace('__SEEDS__',repr(seeds)).replace('__STAGES__',repr(stages))
  write(test/'verify.py',verify);write(test/'test.sh',TEST,0o755)
  write(d/'task.toml',TOML.replace('__CATEGORY__','data-processing' if fam in ('codec','sql') else 'software-engineering'))
  write(d/'environment/Dockerfile',f'FROM {BASE}\nWORKDIR /work\nCOPY work/ /work/\n')
  text=s['OVERVIEW'].strip()+'\n\n'+DOC[fam]+(CLIENV%('12' if fam=='fast' else '60') if fam!='sql' else '\n')
  write(d/'instruction.md',text)
  cid='labcap-'+slug+'-'+str(os.getpid())+'-'+os.urandom(3).hex()
  cmd=['docker','run','--rm','--name',cid,'--network','none','--cpus','1.5','--memory','2g','--pids-limit','96','--read-only','--tmpfs','/tmp:rw,exec,mode=1777,size=400m','-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','-v',f'{pub}:/work:ro','-v',f'{base}/answer:/work/{answer}:ro','-v',f'{test}:/tests:ro','-v',f'{cap}:/capture',BASE,'python3','-B','-c',"import sys;sys.path.insert(0, '/tests');import verify;verify.main(capture=True)"]
  # Nested bind to a nonexistent mount point in a readonly bind fails; create the temporary mount point.
  write(pub/answer,'')
  try:r=subprocess.run(cmd,capture_output=True,timeout=95)
  except subprocess.TimeoutExpired as e:
   subprocess.run(['docker','rm','-f',cid],capture_output=True,timeout=20)
   raise RuntimeError('capture exceeded 95s; likely scale/baseline or solver bug: '+str((e.stderr or b'')[-1000:]))
  (pub/answer).unlink()
  if r.returncode:raise RuntimeError(r.stderr.decode(errors='replace')[-3000:] or str(r.returncode))
  stats=json.loads((cap/'diversity.json').read_text());assert stats['distinct']>=4,'too few distinct meaningful observations: '+str(stats)
  for p in cap.glob('example*'):shutil.copyfile(p,pub/p.name)
  if fam=='fast':shutil.copyfile(cap/'gold.json',test/'expected-digests.json')
  files=[p for p in d.rglob('*') if p.is_file()];assert len(files)<200 and sum(p.stat().st_size for p in files)<4750000,'oversize'
  dest=R/'cand'/slug
  if dest.exists():return
  os.rename(d,dest)
  (R/'stats'/(slug+'.json')).write_text(json.dumps(dict(**stats,hash=dg(dest),fam=fam,tag=tag)))
def action(path):
 slug=path.stem
 try:
  pack(slug,path)
  (R/'err'/(slug+'.txt')).unlink(missing_ok=True)
  print(time.strftime('%H:%M:%S'),'packed',slug,flush=True)
 except Exception as e:
  err=R/'err'/(slug+'.txt');err.write_text(traceback.format_exc()[-5000:])
  print(time.strftime('%H:%M:%S'),'error',slug,str(e).replace('\n',' ')[-220:],flush=True)
def main():
 seen={}
 with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 14) as ex:
  while not (R/'PACK_STOP').exists():
   for p in (R/'raw').glob('*.txt'):
    if (R/'cand'/p.stem).is_dir() or seen.get(p.name)==p.stat().st_mtime_ns:continue
    seen[p.name]=p.stat().st_mtime_ns;ex.submit(action,p)
   time.sleep(1.5)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u pack.py 16 > logs/pack 2>&1