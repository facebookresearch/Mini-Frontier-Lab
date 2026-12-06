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
