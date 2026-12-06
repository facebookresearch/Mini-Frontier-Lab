cat > /tmp/lab/jq.tpl <<'PY'
"""Evaluate a deployment filter with the native jq engine and compare to workstation semantics."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'spec'))
import semantics,profiles
SEEDS=__SEEDS__
STAGES=__STAGES__
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False)
def one(seed,level):
    payload=canon(profiles.make(seed,level))
    if len(payload.encode())>1048576:raise ValueError('job exceeds published input cap')
    expected=semantics.compute(json.loads(payload))
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d,0o755)
        ret=subprocess.run(['jq','-c','-L',d,'-f','/work/filter.jq'],cwd=d,input=payload+'\n',text=True,encoding='utf-8',
                            user=65534,group=65534,extra_groups=(),capture_output=True,timeout=90,
                            env={'PATH':'/usr/local/bin:/usr/bin:/bin','LC_ALL':'C.UTF-8','HOME':d})
    if ret.returncode:raise ValueError(f'jq exited {ret.returncode}: {ret.stderr[-850:]}')
    actual=json.loads(ret.stdout)
    if canon(actual)!=canon(expected):raise ValueError(f'filter returned {str(actual)[:400]}, expected {str(expected)[:400]}')
    return payload,expected
def main(capture=False):
    distinct=set()
    for i,(seed,level) in enumerate(zip(SEEDS,STAGES)):
        try:x,y=one(seed,level)
        except Exception as exc:raise RuntimeError(f'case {i+1}, seed={seed} level={level}') from exc
        distinct.add(canon(y))
        if capture and i==0:
            (Path('/capture')/'example.json').write_text(json.dumps(json.loads(x),indent=1)+'\n')
            (Path('/capture')/'example-result.json').write_text(json.dumps(y,indent=1)+'\n')
    if capture:(Path('/capture')/'diversity.json').write_text(json.dumps(dict(distinct=len(distinct))))
    print(f'{len(SEEDS)} inputs passed')
if __name__=='__main__':main()
PY
cat > /tmp/lab/prompts/jq-doc <<'EOF'
Install the production transformation as **/work/filter.jq**, a standalone filter for jq 1.6. The application passes one UTF-8 JSON document on standard input, evaluates the filter using the jq built-ins with an empty module search directory, and expects exactly one JSON result on standard output and exit status 0. Each job is at most 1 MiB and the invocation has 90 seconds of elapsed time. The engine may run as an ordinary user from another working directory.

**/work/semantics.py** is the authoritative workstation model: for a well-formed input job, the answer is the JSON value of `compute(job)` on that input. The inputs follow the data model described above and are in the domain where this calculation returns a finite JSON value. Preserve array order, object contents, integer values and scalar types; object key order and serialization whitespace are immaterial. A concrete input and its result are supplied as /work/example.json and /work/example-result.json. After installing the filter you can run `jq -c -f /work/filter.jq /work/example.json` to check the example.
EOF
python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/lab/pack.py');s=p.read_text().replace("if fam in ('sql','xslt','ps'):return program","if fam in ('sql','xslt','ps','jq'):return program")
s=s.replace("  s['PROGRAM']=translate(s['CONTRACT'])","  s['PROGRAM']=translate(s['CONTRACT'])\n if fam=='jq':\n  from jqcompile import translate\n  s['PROGRAM']=translate(s['CONTRACT'])")
s=s.replace("'compile':'compile.py'}[fam]","'compile':'compile.py','jq':'filter.jq'}[fam]").replace("('sql','xslt','ps')","('sql','xslt','ps','jq')")
s=s.replace("write(loc/'profiles.py',s['PROFILE']);write(loc/", "if fam!='jq' or loc==spec:write(loc/'profiles.py',s['PROFILE'])\n   write(loc/")
s=s.replace("else 'inter.tpl' if fam in ('rpc','compile') else 'verify.tpl'", "else 'inter.tpl' if fam in ('rpc','compile') else 'jq.tpl' if fam=='jq' else 'verify.tpl'")
s=s.replace("'opt':'math'}.get(fam)","'opt':'math','jq':'jq'}.get(fam)").replace("('xslt','ps','rpc','compile'): tail", "('xslt','ps','rpc','compile','jq'): tail").replace("'opt':'lab-math'}.get(fam,BASE)","'opt':'lab-math','jq':'lab-jq'}.get(fam,BASE)")
p.write_text(s)
p=Path('/tmp/lab/probe.py');s=p.read_text().replace("'rpc','compile'):return","'rpc','compile','jq'):return").replace("'xslt':'transform.xsl'}","'xslt':'transform.xsl','jq':'filter.jq'}").replace("'opt':'lab-math'}","'opt':'lab-math','jq':'lab-jq'}").replace("('ps','xslt','rpc','compile'):","('ps','xslt','rpc','compile','jq'):");p.write_text(s)
p=Path('/tmp/lab/fuzz-in.py');s=p.read_text().replace("sys.path[:0]=['/public','/testing']","sys.path[:0]=['/public','/testing','/testing/spec']").replace("if F=='xslt':verify.one_xslt", "if F=='jq':verify.one(seed,scale);return\n    if F=='xslt':verify.one_xslt");p.write_text(s)
p=Path('/tmp/lab/audit.py');s=p.read_text().replace("if file.suffix=='.bin':s=", """if file.suffix=='.gz':
   import gzip
   try:
    with gzip.open(file,'rt') as inp:s='Gzip-compressed dataset; first 2000 characters:\\n'+inp.read(2000)
   except Exception:s='Compressed binary file, '+str(file.stat().st_size)+' bytes'
  elif file.suffix=='.bin':s=""").replace("else:s=file.read_text()", "else:\n   try:s=file.read_text()\n   except UnicodeDecodeError:s='Binary file, '+str(file.stat().st_size)+' bytes; hex preview: '+file.read_bytes()[:160].hex()")
p.write_text(s)
p=Path('/tmp/lab/sample-control.json');import json;v=json.loads(p.read_text());v['fams']+=['jq','field-inv','field-opt','field-rpc','field-compile','field-fast','field-sql','field-codec'];v['priority'].update({'jq':3,'ps':3,'field-inv':2.0,'field-opt':2.2,'field-rpc':2.5,'field-compile':2.5});p.write_text(json.dumps(v))
PY
cd /tmp/lab && python3 -m py_compile pack.py jqcompile.py audit.py
pkill -TERM -f '^python3 -u pack.py' || true
cd /tmp/lab && python3 -u pack.py 18 >> logs/pack 2>&1