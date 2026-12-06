from pack import *
from sections import parse
NAMES={'jq':'filter.jq','xslt':'migrate.xsl','trigger':'install.sql','synth':'compile'}
FOOT={
'xslt':"""Deliver the complete XSLT 1.0 stylesheet at `/work/migrate.xsl` (no external documents or helper files). The pipeline applies it to each source XML document using libxslt through lxml==6.1.3. Built-in XSLT 1.0 and libxslt's EXSLT functions including node-set are available; external I/O and nonstandard user-defined functions are unavailable.

The normative migration policy is the supplied `transform(xml_text)` in `/work/model.py`. Emit one XML document equivalent to that function's result. Comparison uses expanded element and attribute names, attribute values, child order, and text and tails. Attribute ordering, prefix spelling, comments, processing instructions, XML declarations and whitespace-only text/tails are ignored. Non-blank text is compared without trimming. See `/work/example.xml` and `/work/example-result.xml` for a worked migration.""",
'jq':"""Write the deployable jq 1.6 filter to `/work/filter.jq`. A stock jq process runs `jq -c -f /work/filter.jq` on a single UTF-8 JSON input value and must emit exactly one JSON result and exit successfully. Use a self-contained filter with built-in jq 1.6 operations. The pipeline supplies no external modules, files or variables.

The supplied Python function `evaluate(workload)` in `/work/model.py` is the exact behavioral specification. JSON values are compared after parsing, preserving array order, types and integer values; whitespace and object key order do not matter. A worked input and output are in `/work/example.json` and `/work/example-result.json`. Each such filter invocation has a 45-second wall limit on two CPUs with 4 GiB RAM.""",
'trigger':"""Deliver a SQLite installation script at `/work/install.sql`. The host starts with an empty database containing the schema in `/work/schema.sql` (SQLite 3.40.1, foreign_keys=ON and recursive_triggers=OFF). It applies your script once via executescript, then appends rows to `events` one INSERT at a time. Preserve the inserted event log. Use only built-in SQLite facilities, including JSON1. You may install helper tables, views, indices and triggers.

Create and maintain a **materialized table** named `projection`. Before the first append and after *each* INSERT, the column names and order of `SELECT * FROM projection` must equal `COLUMNS` in `/work/model.py` and the multiset of rows must equal `replay(events_so_far)` in that file. The supplied model is the authoritative state-transition definition. Its input is a list of tuples in insertion order with fields in schema order. Output row order does not matter; duplicate counts and integer/text/NULL values do. In the worked example, `/work/example.json` is a stream of event rows and `/work/example-result.json` gives the projection for each prefix, starting with the empty stream.""",
'synth':"""Install an executable command at `/usr/local/bin/__SLUG__`. It takes no arguments: read a single JSON source value from stdin, write a single JSON deployment artifact to stdout, and exit 0. It runs as an ordinary user from an arbitrary working directory on two CPUs with 4 GiB RAM and a limit of 30 CPU seconds per compilation.

The target format, source semantics, and full operating profile are executable specifications in `/work/model.py`. For a source s, **any** artifact a with `valid(s,a)` true is accepted if for every q yielded by `queries(s)`, `execute(a,q)` equals `interpret(s,q)`. Each query starts with a fresh artifact. Equality is on JSON values, preserving types, array order and integer values; object key order and whitespace do not matter. Sources have at least one compatible artifact. You may use the supplied model when developing or running your compiler. `/work/example.json` is a worked source and `/work/example-result.json` is one legal compilation."""
}
VERIFY="""from pathlib import Path
import json
import checker, model, fixtures
HERE=Path(__file__).resolve().parent
def dump(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)
"""
def verifier(m,s):
    if m=='synth':
        body=f"""from checklib import run
for i,d in enumerate(fixtures.cases(714392)):
    d=json.loads(dump(d))
    a=run('/usr/local/bin/{s}',d,30)
    checker.certify(d,a,model)
"""
    elif m=='trigger':
        body="""schema=(HERE/'schema.sql').read_text()
impl=checker.load_impl('/work/install.sql')
for i,d in enumerate(fixtures.cases(714392)):
    for k,(got,want) in enumerate(checker.snapshots(impl,d,model,schema)):
        if dump(got)!=dump(want):raise ValueError(f'stream {i}, prefix {k}: incorrect projection')
"""
    else:
        body=f"""impl=checker.load_impl('/work/{NAMES[m]}')
for i,d in enumerate(fixtures.cases(714392)):
    got,want,_=checker.comparison(impl,d,model)
    if got!=want:raise ValueError(f'case {{i}}: transformation mismatch')
"""
    return VERIFY+body
def buildx(slug,raw,dest=None):
    m=(R/'ideas'/slug).read_text().split('|',1)[0]
    if m not in NAMES:return build(slug,raw,dest)
    sec=parse(raw);dest=dest or R/'candidates'/slug
    for k in ['TICKET','PROGRAM','CONTRACT','SCENARIOS']+(['SCHEMA'] if m=='trigger' else []):
        if k not in sec:raise ValueError('missing '+k)
    for k in ['CONTRACT','SCENARIOS']+(['PROGRAM'] if m=='synth' else []):compile(sec[k],k,'exec')
    with tempfile.TemporaryDirectory(dir=R/'work',prefix=slug+'-') as temp:
        t=Path(temp);src=t/'src';src.mkdir();task=t/'folder'
        pub=task/'environment/work';tests=task/'tests'
        for p,k in [('model.py','CONTRACT'),('fixtures.py','SCENARIOS'),('answer.py' if m=='synth' else 'program','PROGRAM')]+([('schema.sql','SCHEMA')] if m=='trigger' else []):wr(src/p,sec[k])
        shutil.copy(R/(('xml' if m=='xslt' else m)+'_checker.py'),src/'checker.py')
        shutil.copy(R/'capture_x.py',src/'capture.py')
        base='forge-local-'+m if m in ('jq','xslt') else BASE
        p=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=2','--memory=2g','--pids-limit=64','--tmpfs','/tmp:rw,size=128m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=23','-e','METHOD='+m,'-v',str(src)+':/src:ro',base,'python3','/src/capture.py'],timeout=90,capture_output=True)
        if p.returncode:raise ValueError('capture: '+p.stderr.decode(errors='replace')[-3000:])
        cap=json.loads(p.stdout);sample=cap.pop('example')
        wr(pub/'model.py',sec['CONTRACT']);wr(tests/'model.py',sec['CONTRACT']);wr(tests/'fixtures.py',sec['SCENARIOS'])
        shutil.copy(src/'checker.py',tests/'checker.py')
        if m=='trigger':wr(pub/'schema.sql',sec['SCHEMA']);wr(tests/'schema.sql',sec['SCHEMA'])
        if m=='xslt':wr(pub/'example.xml',sample['input']);wr(pub/'example-result.xml',sample['answer'])
        else:
            for name,v in [('example.json',sample['input']),('example-result.json',sample['answer'])]:wr(pub/name,json.dumps(v,indent=2,ensure_ascii=False)+'\n')
        if m=='synth':
            shutil.copy(R/'checklib.py',tests/'checklib.py')
            sol=('#!/bin/sh\nset -eu\nmkdir -p /usr/local/lib/'+slug+"\ncat > /usr/local/lib/"+slug+"/impl.py <<'FORGE_CODE_EOF'\n"+sec['PROGRAM'].rstrip()+'\nFORGE_CODE_EOF\n'+
                "cat > /usr/local/bin/"+slug+" <<'FORGE_ENTRY_EOF'\n#!/usr/bin/env python3\nimport json,sys\nsys.path[:0]=['/usr/local/lib/"+slug+"','/work']\nfrom impl import solve\njson.dump(solve(json.load(sys.stdin)),sys.stdout,allow_nan=False)\nprint()\nFORGE_ENTRY_EOF\nchmod 0755 /usr/local/bin/"+slug+'\n')
        else:sol="#!/bin/sh\nset -eu\ncat > /work/"+NAMES[m]+" <<'FORGE_CODE_EOF'\n"+sec['PROGRAM'].rstrip()+'\nFORGE_CODE_EOF\n'
        assert 'FORGE_CODE_EOF' not in sec['PROGRAM']
        wr(task/'solution/solve.sh',sol,0o755)
        wr(tests/'verify.py',verifier(m,slug));wr(tests/'test.sh',TEST,0o755)
        docker=(R/'images'/m/'Dockerfile').read_text() if m in ('jq','xslt') else 'FROM '+BASE+'\n'
        wr(task/'environment/Dockerfile',docker+'WORKDIR /work\nCOPY work/ /work/\n');wr(task/'task.toml',TOML)
        wr(task/'instruction.md',sec['TICKET'].strip()+'\n\n'+FOOT[m].replace('__SLUG__',slug)+'\n')
        files=list(task.rglob('*'));size=sum(p.stat().st_size for p in files if p.is_file())
        if len(files)>180 or size>4700000:raise ValueError('oversize')
        cap.update(method=m,rawhash=h(raw),size=size)
        task.rename(dest);return cap

from optwork import OPTIO
FOOT['opt']=OPTIO
