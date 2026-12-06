from live import *
import concurrent.futures as F
def base(m):return {'icupolicy':'forge-local-icu','fontshape':'forge-local-font','ldpolicy':'forge-local-link','windowabi':'forge-local-window','make':'forge-local-make','opt':'forge-opt','xslt':'forge-local-xslt','flowxml':'forge-local-xslt','jq':'forge-local-jq','irjq':'forge-local-jq','flowjq':'forge-local-jq','printps':'forge-local-press'}.get(m,'python:3.12-slim-bookworm')
def facts(p):
    s=p.name;dg=digest(p);out=R/'facts'/s/(dg+'.json');out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():return read(out,{})
    m=method(s)
    try:
        z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=1250m','--pids-limit=35','--tmpfs','/tmp:rw,size=22m','-e','METHOD='+m,'-e','PYTHONDONTWRITEBYTECODE=1','-v',str(R/'observed.py')+':/observe.py:ro','-v',str(p)+':/project:ro',base(m),'python3','/observe.py'],capture_output=True,timeout=55)
        if z.returncode:raise ValueError(z.stderr.decode('utf8','replace')[-380:])
        x=json.loads(z.stdout);js(out,x);return x
    except Exception as e:
        x={'error':repr(e)[:450]};js(out,x);return x
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(8);seen=set()
    while True:
        for p in (R/'finalpool').iterdir():
            if p.name not in seen:seen.add(p.name);ex.submit(facts,p)
        time.sleep(3)
