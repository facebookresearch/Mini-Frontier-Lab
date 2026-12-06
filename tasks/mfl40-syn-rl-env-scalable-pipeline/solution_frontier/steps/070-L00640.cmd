cat > /tmp/lab/inter.tpl <<'PY'
"""Compare the installed client or compiler against the public operational contract."""
from pathlib import Path
import json,os,signal,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'spec'))
FAMILY='__FAMILY__'
SEEDS=__SEEDS__
STAGES=__STAGES__
import profiles
if FAMILY=='rpc':import service
else:import runtime
def canon(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,ensure_ascii=True,separators=(',',':'))
def wire(x):return json.loads(canon(x))
def handle_rpc(instance):
    opening={'header':wire(service.header(instance)),'budget':service.limit(instance)}
    expected=wire(service.expected(instance))
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d,0o755)
        with tempfile.TemporaryFile() as err:
            proc=subprocess.Popen([sys.executable,'-Bu','/work/client.py'],cwd=d,user=65534,group=65534,extra_groups=(),
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding='utf-8',env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':'/tmp','LC_ALL':'C.UTF-8'})
            def timeout(signum,frame):raise TimeoutError('session elapsed time exceeded')
            signal.signal(signal.SIGALRM,timeout);signal.alarm(100)
            def send(x):proc.stdin.write(canon(x)+'\n');proc.stdin.flush()
            try:
                send(opening);count=0
                while True:
                    line=proc.stdout.readline()
                    if not line:
                        err.seek(0);raise RuntimeError(f'client ended without answer: {err.read(600)!r}')
                    msg=json.loads(line)
                    if isinstance(msg,dict) and set(msg)=={'query'}:
                        count+=1
                        if count>opening['budget']:raise ValueError('query budget exhausted')
                        send({'reply':wire(service.reply(instance,msg['query']))})
                    elif isinstance(msg,dict) and set(msg)=={'answer'}:
                        if canon(msg['answer'])!=canon(expected):raise ValueError(f'wrong report: {str(msg["answer"])[:280]} instead of {str(expected)[:280]}')
                        proc.stdin.close()
                        if proc.stdout.read().strip() or proc.wait()!=0:raise ValueError('expected client to exit cleanly after the answer')
                        return opening,expected,count
                    else:raise ValueError('message must have exactly a query or an answer key')
            finally:
                signal.alarm(0)
                if proc.poll() is None:proc.kill()
                proc.wait()
def one(seed,scale):
    job=wire(profiles.make(seed,scale))
    if FAMILY=='rpc':
        public,answer,cost=handle_rpc(job)
        return public,answer,canon(answer),cost
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);folder.chmod(0o755);inp=folder/'source.json';inp.write_text(canon(job));inp.chmod(0o644)
        z=subprocess.run([sys.executable,'-B','/work/compile.py',str(inp)],cwd=d,user=65534,group=65534,extra_groups=(),
                         capture_output=True,timeout=100,env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':'/tmp','LC_ALL':'C.UTF-8'})
        if z.returncode:raise ValueError(f'compiler exited {z.returncode}: {z.stderr[-600:]!r}')
        target=json.loads(z.stdout);canon(target)
    if not runtime.shape(job,target):raise ValueError('target violates runtime.shape')
    observations=[]
    for qseed in [seed^0x7436f24da215,seed^0x5449af03e768e]:
        for probe in runtime.probes(job,qseed):
            probe=wire(probe)
            expected=runtime.run_source(job,probe);got=runtime.run_target(target,probe)
            if canon(expected)!=canon(got):raise ValueError(f'probe {str(probe)[:160]}: expected {str(expected)[:200]} vs {str(got)[:200]}')
            observations.append(expected)
    if not observations:raise ValueError('public probe generator returned no contexts')
    return job,target,canon(observations),len(observations)
def main(capture=False):
    distinct=set();counts=[]
    for i,(seed,scale) in enumerate(zip(SEEDS,STAGES)):
        try:
            x,y,sig,count=one(seed,scale);distinct.add(sig);counts.append(count)
            if capture and i==0:
                (Path('/capture')/'example.json').write_text(json.dumps(x,indent=1)+'\n')
                (Path('/capture')/'example-result.json').write_text(json.dumps(y,indent=1)+'\n')
                if FAMILY=='rpc':
                    (Path('/capture')/'example-data.json').write_text(json.dumps(profiles.make(seed,scale),indent=1)+'\n')
        except Exception as exc:raise RuntimeError(f'seed={seed}, scale={scale}') from exc
    if capture:(Path('/capture')/'diversity.json').write_text(json.dumps({'distinct':len(distinct),'max_work':max(counts)}))
    print(f'{len(SEEDS)} independent instances passed')
if __name__=='__main__':main()
PY
cat > /tmp/lab/prompts/rpc-doc <<'EOF'
Implement **/work/client.py**, an offline data-service client. The service holds an instance; your process receives only the opening message and replies to its requests. The authoritative dataset profile is `make(seed, scale)` in **/work/profiles.py** for nonnegative 63-bit seeds and scales 1..4, read back as JSON. The precise interface, index semantics, budget and requested result are the public functions **header, reply, limit and expected in /work/service.py**. Index requests must be valid for the instance. This service uses independent, read-only queries.

Wire protocol: the caller runs `python3 -Bu /work/client.py` from a temporary working directory as an ordinary user. Messages are one UTF-8 JSON object per line. First read `{"header": H, "budget": B}`, where H = header(instance), B = limit(instance). To make one query, print and flush `{"query": Q}`, then read `{"reply": R}` where R = reply(instance,Q). Each query costs one unit, including repeated queries. Make at most B. To finish, print `{"answer": A}` and exit 0; no response follows an answer. Each message has exactly the indicated keys; stdout is for protocol messages only. A must match the JSON value of expected(instance): arrays are ordered, scalar types matter, and object order and whitespace do not. Each session has a 100-second elapsed time limit.

For local debugging, /work/example-data.json is one complete example service instance. Its opening message is /work/example.json and its requested report is /work/example-result.json. An operational client cannot assume access to the service's instance or its seed.
EOF
cat > /tmp/lab/prompts/compile-doc <<'EOF'
Implement **/work/compile.py**. The caller invokes `python3 /work/compile.py SOURCE.json` as an ordinary user from a separate working directory with an absolute path to a source artifact. Print one deployable target artifact as JSON on stdout and exit 0 within 100 seconds for each source.

The public module **/work/runtime.py** is the exact operational contract. For a parsed source s and your printed target t, `shape(s,t)` must hold. For every valid query context q, `run_target(t,q)` must produce the same JSON value as `run_source(s,q)`. Object order and whitespace are immaterial; array order and scalar types matter. Any target meeting the structural and behavioral requirements is valid. You can import runtime helpers. Supported source artifacts are the JSON values generated by `make(seed, scale)` in **/work/profiles.py**, for nonnegative 63-bit seeds and scales 1 through 4. Supported query contexts for a source are the JSON values generated by `probes(s, seed)` in runtime.py for nonnegative 63-bit seeds; runtime evaluation happens after compilation, and the compiler receives neither the seeds nor the contexts. A small source and one compatible target are provided in /work/example.json and /work/example-result.json. Python 3.12 and its standard library are installed.
EOF
cat > /tmp/lab/rpc-wrap <<'EOF'

if __name__ == '__main__':
    import json,sys
    opening=json.loads(sys.stdin.readline())
    def ask(q):
        print(json.dumps({'query':q},allow_nan=False),flush=True)
        return json.loads(sys.stdin.readline())['reply']
    result=solve(opening['header'],opening['budget'],ask)
    print(json.dumps({'answer':result},allow_nan=False),flush=True)
EOF
python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/lab/pack.py');s=p.read_text()
s=s.replace("if fam in ('sql','xslt','ps'):return program","if fam in ('sql','xslt','ps'):return program\n if fam=='rpc':return program.rstrip()+'\\n'+(R/'rpc-wrap').read_text()")
s=s.replace('"opt":("solve",','"compile":("compile_source","json.loads(Path(sys.argv[1]).read_bytes())"),"opt":("solve",')
s=s.replace("'ps':'filter.ps'}[fam]","'ps':'filter.ps','rpc':'client.py','compile':'compile.py'}[fam]")
s=s.replace("('decode' if fam=='codec' else 'solve')","({'codec':'decode','compile':'compile_source'}.get(fam,'solve'))")
s=s.replace("write(loc/'semantics.py',s['CONTRACT'])","write(loc/{'rpc':'service.py','compile':'runtime.py'}.get(fam,'semantics.py'),s['CONTRACT'])")
s=s.replace("'native.tpl' if fam in ('xslt','ps') else 'verify.tpl'","'native.tpl' if fam in ('xslt','ps') else 'inter.tpl' if fam in ('rpc','compile') else 'verify.tpl'")
s=s.replace("if fam in ('xslt','ps'): tail=", "if fam in ('xslt','ps','rpc','compile'): tail=")
p.write_text(s)
p=Path('/tmp/lab/fuzz-in.py');s=p.read_text().replace("import profiles,semantics\nF=os.environ['FAMILY']", "import profiles\nF=os.environ['FAMILY']\nif F not in ('rpc','compile'):import semantics");p.write_text(s)
PY
pkill -TERM -f '^python3 -u pack.py' || true
cd /tmp/lab && python3 -u pack.py 18 >> logs/pack 2>&1