from pathlib import Path
import argparse, hashlib, json, time, shutil, subprocess
from api import ROOT
p=argparse.ArgumentParser()
p.add_argument("--rank",type=int,default=-1);p.add_argument("--start",type=int,default=1);p.add_argument("batch");p.add_argument("-n",type=int,default=16);p.add_argument("-k",type=int,default=4);p.add_argument("-w",type=int,default=64)
p.add_argument("--source",default="candidates");p.add_argument("--list");p.add_argument("--exclude-sampled",action="store_true")
a=p.parse_args()
d=ROOT/'studies'/a.batch
d.mkdir(parents=True,exist_ok=True);tasks=d/'original';tasks.mkdir(exist_ok=True)
def digest(t):
    h=hashlib.sha256()
    for x in sorted(t.rglob('*')):
        if x.is_file():
            h.update(str(x.relative_to(t)).encode());h.update(x.read_bytes())
    return h.hexdigest()
if not (d/'tasks.list').exists():
    while True:
        if a.list:avail=[ROOT/a.source/s for s in Path(a.list).read_text().splitlines()]
        else:
            avail=sorted([t for t in (ROOT/a.source).iterdir() if not t.name.startswith('.') and (t/'task.toml').is_file()],key=lambda t:t.stat().st_mtime_ns)
            if a.exclude_sampled:
                prev={json.loads(f.read_text())['digest'] for f in (ROOT/'registry').glob('*.json')}
                avail=[t for t in avail if digest(t) not in prev]
        if len(avail)>=a.n:break
        time.sleep(5)
    for t in avail[:a.n]:
        shutil.copytree(t,tasks/t.name);key=digest(tasks/t.name)
        (ROOT/'registry'/f'{a.batch}-{t.name}.json').write_text(json.dumps(dict(task=t.name,digest=key,k=a.k,start=a.start,rank=a.rank)))
    (d/'tasks.list').write_text(''.join(t.name+'\n' for t in avail[:a.n]))
print('Starting',a.batch,flush=True)
import os
runner='/app/harness/sample.sh' if a.start==1 else str(ROOT/'sample_seeds.sh')
if a.rank>=0:runner=str(ROOT/'sample_ranked.sh')
subprocess.run(['bash',runner,str(tasks),str(d/'tasks.list'),str(a.k),str(d/'samples'),str(a.w)],check=True,env={**os.environ,"RSI_SAMPLE_FIRST_SEED":str(a.start),"RSI_SAMPLE_RELAY_PORT":str(18081+a.rank)})
