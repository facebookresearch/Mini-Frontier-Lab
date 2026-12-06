import collections,hashlib,json,shutil,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from api import ROOT
from selection import read,qualified
from sharedhash import digest
D=ROOT/'final-stability';D.mkdir(exist_ok=True)
def risk(r):
    p=Path(r['path'])
    f=p/'tests'/'scenarios.py'
    src=f.read_text() if f.exists() else (p/'tests'/'cases.py').read_text() if (p/'tests'/'cases.py').is_file() else ''
    terms=('Popen(','time.sleep(', 'time.monotonic(', 'waitpid','pg_ctl','initdb','submodule','uuid4(','tempfile.','time.time(','threading.','socket.','asyncio.')
    live=sum(t in src for t in terms)
    elapsed=read(Path(r['receipt']))['seconds']
    return (int(live>=1)+int(r['kind']=='perf_prompt'), live, min(400,elapsed))
def run(batch,rows):
    w=D/('batch-'+str(batch));ts=w/'tasks';ts.mkdir(parents=True,exist_ok=True)
    for r in rows:shutil.copytree(r['path'],ts/r['name'])
    with (w/'console.log').open('w') as fp:
        subprocess.run(['bash','/app/harness/check_tasks.sh',str(ts),'','8'],stdout=fp,stderr=subprocess.STDOUT)
    for r in rows:
        n,k=r['name'],r['key'];path=w/'check_results'/n/'task.json';v=read(path,{})
        if not v or v.get('infra_error'):continue
        if not qualified(v):
            dest=ROOT/'specific-findings'/n/(k+'.txt');dest.parent.mkdir(exist_ok=True)
            detail=f'A separate repeated official stability run on the IDENTICAL task content produced oracle={v.get("oracle")}, untouched={v.get("nop")} and regrade={v.get("regrade")}. Inspect the observed outputs at {path}.'
            if not dest.exists():dest.write_text(detail)
            print('repeat inconsistency',n,detail,flush=True)
    print('completed stability batch',batch,len(rows),flush=True)
rows=read(ROOT/'selection/published.json',[])
groups=collections.defaultdict(list)
for r in rows:
    if (D/'by-name'/r['name']).exists():continue
    groups[r['kind']].append(r)
for kind in groups:groups[kind].sort(key=risk,reverse=True)
# Target slow/stress and clock/service-heavy projects plus representative independent families.
pool=groups['repospec'][:16]+groups['perf_prompt'][:10]+groups['source_prompt'][:4]+groups['plan_prompt'][:6]+groups['sql_prompt'][:2]+groups['cli_prompt'][:6]
bucket=[pool[i::5] for i in range(5)]
with ThreadPoolExecutor(max_workers=5) as ex:list(ex.map(lambda pair:run(*pair),enumerate(bucket)))
