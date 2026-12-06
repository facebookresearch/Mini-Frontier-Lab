from pathlib import Path
import json,re,os,sys,time,hashlib,traceback,shutil,subprocess,tempfile,random,math
from concurrent.futures import ThreadPoolExecutor
from sections import body
R=Path('/tmp/lab')
BASE='python:3.12-slim-bookworm'
def sections(s):
 s=re.sub(r'(?mi)^[ \t]*(?:#{1,4}[ \t]+|\*\*)(OVERVIEW|SCHEMA|CONTRACT|PROGRAM|PROFILE)(?:\*\*)?[ \t]*$',r'=== \1 ===',s)
 marks=list(re.finditer(r'===[ \t]*(OVERVIEW|SCHEMA|CONTRACT|PROGRAM|PROFILE|END)[ \t]*===',s))
 result={}
 for i,m in enumerate(marks):
  k=m[1];txt=s[m.end():marks[i+1].start() if i+1<len(marks) else None].strip()
  if k not in ('OVERVIEW','END'):
   blocks=re.findall(r'```(?:python3?|sqlite3?|sql|py|text|xslt|xsl|xml|postscript)?[ \t]*\r?\n(.*?)\n[ \t]*```',txt,flags=re.S|re.I)
   if blocks:txt=max(blocks,key=len)
  result[k]=body(txt)
 return result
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
 if fam in ('sql','xslt','ps','jq'):return program
 if fam=='rpc':return program.rstrip()+'\n'+(R/'rpc-wrap').read_text()
 ext={"fast":("solve","json.loads(Path(sys.argv[1]).read_bytes())"),"inv":("solve","json.loads(Path(sys.argv[1]).read_bytes())"),"compile":("compile_source","json.loads(Path(sys.argv[1]).read_bytes())"),"opt":("solve","json.loads(Path(sys.argv[1]).read_bytes())"),"codec":("decode","Path(sys.argv[1]).read_bytes()")}[fam]
 return program.rstrip()+"\n\nif __name__ == '__main__':\n    import json, sys\n    from pathlib import Path\n    print(json.dumps("+ext[0]+"("+ext[1]+"), allow_nan=False))\n"
def pack(slug,path,tag=''):
 info=json.loads((R/'work'/f'{slug}.info').read_text());fam=info['fam']
 s=sections(path.read_text())
 if fam=='ps':
  from pscompile import translate
  srcalt=R/'portable'/(slug+'.py')
  s['PROGRAM']=translate(srcalt.read_text() if srcalt.exists() else s['CONTRACT'])
 if fam=='jq':
  from jqcompile import translate
  srcalt=R/'portable'/(slug+'.py')
  s['PROGRAM']=translate(srcalt.read_text() if srcalt.exists() else s['CONTRACT'])
 assert {'CONTRACT','PROGRAM','OVERVIEW','PROFILE'}<=s.keys(),str(s.keys())
 answer={'sql':'report.sql','fast':'compute.py','inv':'recover.py','codec':'decode.py','opt':'recover.py','xslt':'transform.xsl','ps':'filter.ps','rpc':'client.py','compile':'compile.py','jq':'filter.jq'}[fam]
 for k in ('PROFILE','CONTRACT')+(() if fam in ('sql','xslt','ps','jq') else ('PROGRAM',)):
  compile(s[k],k,'exec')
 assert len(s['PROGRAM'])>280,'trivial program size'
 if fam not in ('sql','xslt','ps','jq'):assert re.search(r'\bdef\s+'+({'codec':'decode','compile':'compile_source'}.get(fam,'solve'))+r'\s*\(',s['PROGRAM']), 'missing entry function'
 assert re.search(r'\bdef\s+make\s*\(',s['PROFILE']), 'missing profile function'
 assert not re.search(r'if\s+__name__\s*==',s['PROGRAM']) if fam not in ('sql','xslt','ps','jq') else True,'reference already has a CLI'
 seedbase=int.from_bytes(hashlib.blake2s(slug.encode()).digest()[:8],'little')
 rng=random.Random(seedbase)
 stages=[1,1,1,1,2,2,2,2,2,2,3,3,3,3,4,4,4,4] if fam!='fast' else [1,1,1,1,1,1,2,2,2,2,2,2,3,3,4,4]
 seeds=[rng.randrange(1<<62) for x in stages]
 with tempfile.TemporaryDirectory(dir=R/'tmp',prefix=slug+'-') as td:
  base=Path(td);d=base/'task';pub=d/'environment/work';test=d/'tests'
  spec=test/'spec';cap=base/'cap';cap.mkdir()
  for loc in (pub,spec):
   if fam!='jq' or loc==spec:write(loc/'profiles.py',s['PROFILE'])
   write(loc/{'rpc':'service.py','compile':'runtime.py'}.get(fam,'semantics.py'),s['CONTRACT'])
   if fam=='sql':write(loc/'schema.sql',s['SCHEMA'])
  program=script(fam,s['PROGRAM'])
  write(base/'answer',program)
  write(d/'solution/solve.sh',f"#!/bin/bash\nset -euo pipefail\ncat > /work/{answer} <<'REFERENCE_END'\n"+program.rstrip()+"\nREFERENCE_END\n"+f"chmod 0644 /work/{answer}\n",0o755)
  verify=(R/('native.tpl' if fam in ('xslt','ps') else 'inter.tpl' if fam in ('rpc','compile') else 'jq.tpl' if fam=='jq' else 'verify.tpl')).read_text().replace('__FAMILY__','inv' if fam=='opt' else fam).replace('__SEEDS__',repr(seeds)).replace('__STAGES__',repr(stages))
  write(test/'verify.py',verify);write(test/'test.sh',TEST,0o755)
  write(d/'task.toml',TOML.replace('__CATEGORY__','data-processing' if fam in ('codec','sql') else 'software-engineering'))
  build={'xslt':'xml','ps':'ps','opt':'math','jq':'jq'}.get(fam)
  pre=(R/('build-'+build)/'Dockerfile').read_text().rstrip()+'\n' if build else f'FROM {BASE}\n'
  write(d/'environment/Dockerfile',pre+'WORKDIR /work\nCOPY work/ /work/\n')
  if fam=='ps':
   shutil.copyfile(R/'run-press.py',pub/'run-press.py');shutil.copyfile(R/'run-press.py',spec/'run-press.py')
  if fam in ('xslt','ps','rpc','compile','jq'): tail=(R/'prompts'/(fam+'-doc')).read_text()
  else:
   tail=DOC['inv' if fam=='opt' else fam]+(CLIENV%('12' if fam=='fast' else '60') if fam!='sql' else '\n')
   if fam=='opt':tail=tail.replace('Python 3.12 and its standard library are installed.', 'Python 3.12 is installed with NumPy 2.2.6, SciPy 1.14.1, SymPy 1.14.0, mpmath 1.3.0 and z3-solver 5.3.2.0.')
  text=s['OVERVIEW'].strip()+'\n\n'+tail
  write(d/'instruction.md',text)
  cid='labcap-'+slug+'-'+str(os.getpid())+'-'+os.urandom(3).hex()
  cmd=['docker','run','--rm','--name',cid,'--network','none','--cpus','1.5','--memory','2g','--pids-limit','96','--read-only','--tmpfs','/tmp:rw,exec,mode=1777,size=400m','-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','-v',f'{pub}:/work:ro','-v',f'{base}/answer:/work/{answer}:ro','-v',f'{test}:/tests:ro','-v',f'{cap}:/capture',({'xslt':'lab-xslt','ps':'lab-ps','opt':'lab-math','jq':'lab-jq'}.get(fam,BASE)),'python3','-B','-c',"import sys;sys.path.insert(0, '/tests');import verify;verify.main(capture=True)"]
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
 seen={};force=set(os.environ.get('PACK_RETRY_FAMS','').split(','))
 for p in (R/'raw').glob('*.txt'):
  e=R/'err'/(p.stem+'.txt')
  try:
   fam=json.loads((R/'work'/(p.stem+'.info')).read_text())['fam']
   if e.exists() and e.stat().st_mtime_ns>=p.stat().st_mtime_ns and fam not in force:seen[p.name]=p.stat().st_mtime_ns
  except Exception:pass
 with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 14) as ex:
  while not (R/'PACK_STOP').exists():
   for p in (R/'raw').glob('*.txt'):
    if (R/'cand'/p.stem).is_dir() or seen.get(p.name)==p.stat().st_mtime_ns:continue
    seen[p.name]=p.stat().st_mtime_ns
    try:fam=json.loads((R/'work'/(p.stem+'.info')).read_text())['fam']
    except Exception:continue
    if fam in ('synth','releng','diagnose','qualification','campaign'):continue
    ex.submit(action,p)
   time.sleep(1.5)
if __name__=='__main__':main()
