from pathlib import Path
import json,sys,os,subprocess,tempfile,time
D=Path(__file__).absolute().parent;sys.path.insert(0,str(D/'spec'))
from replay import bind,accepts
from exercise import build
SEEDS=__SEEDS__
MAX_LEVEL=__MAX_LEVEL__
def main(capture=False,extra=False):
    with tempfile.TemporaryDirectory() as d:
        so=Path(d)/'twin.so'
        subprocess.run(['cc','-O2','-std=c99','-shared','-fPIC',str(D/'spec/twin.c'),'-o',str(so)],check=True,timeout=30);cell=bind(so)
        seeds=[31651,144031,13086219231,2092666183415] if extra else SEEDS;distinct=set();idle=0;mx=0.
        for i,seed in enumerate(seeds):
            book=build(seed,1+i%MAX_LEVEL,cell)
            with tempfile.TemporaryDirectory() as q:
                tmp=Path(q);tmp.chmod(0o755);inp=tmp/'order.json';inp.write_text(json.dumps(book));inp.chmod(0o644);start=time.monotonic()
                z=subprocess.run([sys.executable,'-B','/work/plan.py',str(inp)],user=65534,group=65534,extra_groups=(),cwd=q,env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':q,'LC_ALL':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,timeout=100);mx=max(mx,time.monotonic()-start)
                if z.returncode:raise ValueError('planner failed '+repr(z.stderr[-450:]))
                v=json.loads(z.stdout)
            if not accepts(book,v,cell):raise ValueError('plan violates the public field contract')
            distinct.add(tuple(v));idle+=int(accepts(book,[0]*len(v),cell))
            if capture and i==0:
                Path('/capture/example.json').write_text(json.dumps(book,indent=1)+'\n');Path('/capture/example-plan.json').write_text(json.dumps(v)+'\n')
        if capture:Path('/capture/stats.json').write_text(json.dumps(dict(distinct=len(distinct),idle=idle,slowest=mx)))
    print('All field sequences satisfy the transition, checkpoints and budget')
if __name__=='__main__':main()
